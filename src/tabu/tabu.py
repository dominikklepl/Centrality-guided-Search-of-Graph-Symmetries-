"""Robust taboo search for approximate graph symmetry.

Tabu search is due to Glover (1986, 1989, 1990). The concrete variant here --
full swap neighbourhood scanned every iteration, O(1) move evaluation from a
maintained delta table, tabu tenure drawn uniformly from [0.9n, 1.1n], and an
aspiration criterion that overrides the tabu status of any move improving the
incumbent best -- is the robust taboo search (Ro-TS) of

    E. D. Taillard (1991), "Robust taboo search for the quadratic assignment
    problem", Parallel Computing 17(4-5), 443-455.

Taillard distributes a reference implementation, `tabou_qap.cpp`, free for
non-commercial use with acknowledgement:

    http://mistic.heig-vd.ch/taillard/codes.dir/tabou_qap.cpp

That host was unreachable when this module was written (2026-07-31), so no code
was copied from it; the implementation follows the published descriptions,
specifically the restatement and the delta formulas in G. Paul (2010), EJOR
209(3), 215-218 (arXiv:1009.4880). The acknowledgement is recorded here anyway,
since the algorithm and its parameter defaults are Taillard's work.

Three things differ from stock Ro-TS, all forced by our problem:

1. Flow and distance are the same matrix. Our objective is
   ||A - P A P^T||_F^2 = 2||A||_F^2 - 2 tr(A P A P^T), a QAP with B = A, so the
   identity permutation is a global optimum with value 0 and an unmodified Ro-TS
   would return it immediately. We therefore carry over the constraint the
   simulated annealing code already uses, tr(P) <= mfp with mfp = n-2, which
   bars the identity and nothing else (see `src/annealing/sprime.py`).
2. Moves are ranked on the reported objective S' = D / (n(n-1) - F(F-1)), not on
   the raw QAP cost D. The delta table gives every candidate's dD in O(1) and
   the fixed-point count changes by an O(1) rule, so the full scan stays O(n^2).
3. Long-term (frequency-based) memory is omitted; this is the standard
   short-term-memory variant.
"""

import numpy as np

from .delta import apply_swap, build_delta, cost, permuted
from ..utils.objective import restart_key

INF = np.inf


def sprime(D, n, F):
    """S' = ||A - P A P^T||_F^2 / (n(n-1) - F(F-1))."""
    return float(D) / (n * (n - 1) - F * (F - 1))


def _random_start(n, rng):
    """A permutation with no fixed points, as `src/annealing/sa.py` uses."""
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return list(int(v) for v in perm)


def _feasible_start(n, rng, mfp, init):
    """The permutation the run starts from.

    `init` is used when it is a permutation of 0..n-1 within the fixed-point
    budget; otherwise the run falls back to a random derangement. Silently
    falling back rather than raising keeps the memetic arm honest -- a
    front-end that returns an infeasible permutation costs that restart its
    warm start, not the whole run.
    """
    if init is None:
        return _random_start(n, rng)
    sigma = [int(v) for v in init]
    if sorted(sigma) != list(range(n)):
        return _random_start(n, rng)
    if sum(1 for i, v in enumerate(sigma) if i == v) > mfp:
        return _random_start(n, rng)
    return sigma


def _audit_state(A, n, sigma, delta, D, F, fix, P, mfp, it):
    """Assert the incremental bookkeeping still equals a from-scratch recompute.

    Every quantity the scan depends on is maintained incrementally for speed:
    `D` by `apply_swap`, `delta` by its rank-one update, and `F`/`fix`/`P` by the
    O(1) rules below. A silent drift in any of them would not raise -- it would
    quietly change which move looks best and, worse, which state is recorded as
    the incumbent, while the score `robust_tabu` finally returns is recomputed
    from scratch and so still looks honest. That is exactly the failure mode a
    reported result cannot survive, so it is checked here rather than assumed.

    O(n^3) per call. Off in every production path; switched on by `audit=True`,
    which only the tests use.
    """
    assert sorted(sigma) == list(range(n)), f"it {it}: sigma is not a permutation"
    assert D == cost(A, sigma), f"it {it}: D drifted from ||A - PAP^T||_F^2"
    assert np.array_equal(delta, build_delta(A, sigma)), f"it {it}: delta drifted"
    truth = np.array([sigma[i] == i for i in range(n)], dtype=np.int64)
    assert np.array_equal(fix, truth), f"it {it}: fix drifted"
    assert F == int(truth.sum()), f"it {it}: F drifted"
    assert F <= mfp, f"it {it}: F={F} exceeds the cap {mfp}"
    Ptrue = np.zeros((n, n), dtype=np.int64)
    Ptrue[np.arange(n), sigma] = 1
    assert np.array_equal(P, Ptrue), f"it {it}: P drifted"


def _one_run(A, n, iterations, tenure_lo, tenure_hi, mfp, rng, guidance, init=None,
             audit=False, patience=None, bias=None, bias_strength=0.0):
    sigma = _feasible_start(n, rng, mfp, init)
    Ap = permuted(A, sigma).copy()
    delta = build_delta(A, sigma)
    D = cost(A, sigma)

    idx = np.arange(n)
    fix = np.array([sigma[i] == i for i in range(n)], dtype=np.int64)
    F = int(fix.sum())
    # P[u, v] = 1 iff sigma(u) = v; the pair (u,v) gains a fixed point when the
    # swap sends u to itself, i.e. when sigma(v) = u.
    P = np.zeros((n, n), dtype=np.int64)
    P[idx, sigma] = 1

    # tabu_until[i, k]: iteration up to which placing image k at position i is
    # forbidden. Taillard's structure exactly.
    tabu_until = np.zeros((n, n), dtype=np.int64)

    upper = np.triu(np.ones((n, n), dtype=bool), k=1)

    best_state, best = list(sigma), sprime(D, n, F)
    last_improved, used = 0, 0

    for it in range(1, iterations + 1):
        used = it
        # Stagnation stop. Ro-TS as published runs a fixed iteration count, so
        # the budget has to be set to the slowest graph in the corpus and every
        # other graph pays for it. The incumbent best is monotone in the budget
        # (`tests/test_tabu.py:test_more_iterations_do_not_hurt`), so stopping
        # after `patience` iterations without an improvement is the only way to
        # raise the cap far enough that the search has genuinely converged
        # without the cost scaling with the cap. Applied identically to both
        # ablation arms, like the cap itself.
        if patience is not None and it - last_improved > patience:
            used = it - 1
            break
        # Fixed-point count of every candidate, in one O(n^2) expression.
        F_new = F - fix[:, None] - fix[None, :] + P + P.T
        feasible = upper & (F_new <= mfp)
        if not feasible.any():
            break
        if guidance is not None:
            restricted = feasible & guidance(sigma)
            # Guidance only narrows the scan; if it narrows it to nothing this
            # iteration, fall back to the full neighbourhood rather than stall.
            if restricted.any():
                feasible = restricted

        # The denominator is positive wherever the move is feasible (F <= n-2
        # gives at least 4n-6); elsewhere it can vanish, so keep it out of the
        # division rather than dividing and discarding.
        denom = np.where(feasible, n * (n - 1) - F_new * (F_new - 1), 1)
        cand = np.where(feasible, (D + delta) / denom, INF)

        # Guidance as a bias on the ranking rather than a cut of the scan. The
        # candidate S' values within one iteration span a narrow range, so a raw
        # centrality gain would either dominate the objective or vanish against
        # it depending on n, the centrality and beta. Standardising the gain over
        # the feasible moves and scaling it by the spread of the candidate
        # scores makes `bias_strength` a scale-free statement -- "shift the
        # ranking by this many standard deviations of S'" -- that means the same
        # thing at n=20 and n=100. That matters: the SGGA guidance term turned
        # out to be ~10x louder at n=20 than at n=100 purely through scale.
        sel = cand
        if bias is not None and bias_strength:
            finite = np.isfinite(cand)
            g = bias(sigma)[finite]
            sd = g.std()
            if sd > 0:
                shift = np.zeros_like(cand)
                shift[finite] = (g - g.mean()) / sd
                # Subtracted: a high centrality gain should make a move *more*
                # attractive, and the search minimises.
                sel = np.where(finite,
                               cand - bias_strength * cand[finite].std() * shift,
                               INF)

        # tabu[u,v]: both attributes the swap would restore are forbidden.
        t_uv = tabu_until[idx[:, None], np.asarray(sigma)[None, :]]
        is_tabu = (t_uv > it) & (t_uv.T > it)
        # Aspiration on the true S', never the biased ranking: a move is exempt
        # from the tabu list because it genuinely beats the incumbent, and
        # guidance must not be able to manufacture that exemption.
        allowed = np.where(is_tabu & (cand >= best), INF, sel)

        pool = allowed if np.isfinite(allowed).any() else sel
        r, s = np.unravel_index(np.argmin(pool), pool.shape)
        r, s = int(r), int(s)

        image_r, image_s = sigma[r], sigma[s]
        D += apply_swap(delta, A, Ap, sigma, r, s)

        # Bookkeeping the swap implies, all O(1).
        F = int(F_new[r, s])
        fix[r] = sigma[r] == r
        fix[s] = sigma[s] == s
        P[r, image_r] = P[s, image_s] = 0
        P[r, sigma[r]] = P[s, sigma[s]] = 1

        tenure = int(rng.integers(int(tenure_lo * n), max(int(tenure_hi * n), 1) + 1))
        tabu_until[r, image_r] = it + tenure
        tabu_until[s, image_s] = it + tenure

        if audit:
            _audit_state(A, n, sigma, delta, D, F, fix, P, mfp, it)

        score = sprime(D, n, F)
        if score < best:
            best, best_state = score, list(sigma)
            last_improved = it

    return best_state, best, used


def robust_tabu(A, iterations=10000, tenure_lo=0.9, tenure_hi=1.1, runs=1,
                fp=None, seed=None, guidance=None, init=None, audit=False,
                patience=None, stats=None, bias=None, bias_strength=0.0):
    """Approximate the symmetry of `A` by robust taboo search.

    Same contract as `src/annealing/sa.py:annealing`: returns
    `(best_state, best_sprime)` with the score recomputed from scratch from the
    returned permutation rather than trusted from the incremental bookkeeping.

    `fp` is the maximum number of fixed points allowed; the default n-2 excludes
    only the identity. `guidance`, if given, is called once per iteration with
    the current permutation and returns a boolean mask of the pairs worth
    scanning -- this is how the centrality-guided arm (`tabu_centrality.py`)
    enters. It only narrows the scan, and is ignored on any iteration where it
    would leave no feasible move.

    `bias` is the other way the same guidance can enter, and the two are
    independent: it is called once per iteration with the current permutation
    and returns a real-valued gain per swap, which shifts the *ranking* of the
    moves that were scanned instead of deciding which ones are scanned at all.
    `bias_strength` is that shift in standard deviations of the candidate S'
    within the iteration, so 0 reproduces the plain arm exactly and the same
    value means the same thing at every n. A restriction can only ever remove
    the best move from view; a bias can promote a move the raw objective ranks
    second, which is what a tabu search -- whose own memory already handles the
    "do not rescan bad swaps" job a restriction does -- has room to use.

    `init` replaces the random derangement each run starts from. Since a run
    records its starting permutation as the incumbent best before the first
    move, the returned S' can never exceed the S' of `init`: warm-starting is
    monotone by construction, which is what `src/basin/memetic.py` relies on.
    All `runs` start from the same `init` and differ only in the tenure draws.

    `patience` stops a run once that many iterations have passed without the
    incumbent best improving; `None` runs the full `iterations` count, which is
    stock Ro-TS. Since the incumbent is monotone in the budget, stopping only
    ever costs iterations that had produced nothing, which is what makes a large
    `iterations` affordable.

    `stats`, if a dict is passed, receives `iterations_used` (summed over runs)
    and `iterations_offered` (`runs * iterations`) -- the evidence that the cap
    was high enough to be irrelevant, which is the claim a fixed budget has to
    support.

    `audit=True` recomputes the whole incremental state from scratch after every
    iteration and asserts it matches (see `_audit_state`). O(n^3) per iteration;
    for the tests only.
    """
    A = np.asarray(A, dtype=np.int64)
    n = A.shape[0]
    mfp = n - 2 if fp is None else fp
    rng = np.random.default_rng(seed)

    best_state, best_energy, best_key = None, None, None
    total_used = 0
    for _ in range(runs):
        state, reported, used = _one_run(A, n, iterations, tenure_lo, tenure_hi, mfp,
                                         rng, guidance, init=init, audit=audit,
                                         patience=patience, bias=bias,
                                         bias_strength=bias_strength)
        total_used += used
        fps = sum(1 for i, v in enumerate(state) if i == v)
        e = sprime(cost(A, state), n, fps)
        # Cheap and unconditional: the from-scratch score of the returned state
        # must equal the incremental score that made it the incumbent. This is
        # the one check that would catch a bookkeeping drift in production, and
        # it costs one O(n^2) recompute per run.
        if abs(e - reported) > 1e-9 * max(1.0, abs(e)):
            raise AssertionError(
                f"tabu bookkeeping drift: incremental S'={reported!r} but the "
                f"returned permutation scores {e!r}")
        if fps > mfp:
            raise AssertionError(
                f"tabu returned a permutation with F={fps} above the cap {mfp}")
        # Non-degenerate restarts first, then score; see
        # src/utils/objective.py:restart_key and docs/selection_protocol.md.
        key = restart_key(e, fps, n)
        if best_key is None or key < best_key:
            best_state, best_energy, best_key = state, e, key

    if stats is not None:
        stats["iterations_used"] = total_used
        stats["iterations_offered"] = runs * iterations
    return best_state, best_energy
