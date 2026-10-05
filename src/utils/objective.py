"""Scoring, decoding and restart machinery shared by the population metaheuristics.

PSO and DE need the same four things: the symmetry scores, a rounding from a
continuous matrix to a permutation, the centrality-similarity matrix that defines
the guided variants, and a best-of-``n_runs`` wrapper. One definition keeps a
guided variant differing from its unguided counterpart only in the guidance;
feasible set, decoding and restart budget would otherwise be confounds.

``symmetry_metrics`` mirrors ``scripts/hyperopt_common.py`` term for term.
``objective`` mirrors it in the metric and diverges in the feasible set -- see
its docstring. ``tests/test_objective_matches_hyperopt.py`` asserts both the
agreement and the intended divergence; hyperopt_common is not imported directly
because ``src/`` importing from ``scripts/`` inverts the dependency.
"""

import os
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .centrality import eigenvector_centrality_safe

# Value returned for an infeasible solution. Matches hyperopt_common.REJECT_SCORE:
# large enough to dominate any real score, finite so that a mean over graphs stays
# usable and a population method can still rank two infeasible candidates.
REJECT_SCORE = 1000.0

CENTRALITY_TYPES = ("eigenvector", "betweenness", "degree", "clustering")


def symmetry_metrics(A: np.ndarray, P: np.ndarray) -> Dict[str, float]:
    """Both symmetry scores, the mismatch and the fixed-point count.

    ``S``  = D / (n(n-1))                  -- raw symmetry score
    ``S'`` = D / (n(n-1) - F(F-1))         -- fixed-point-normalised score

    where ``D = ||A - P A P^T||_F^2`` and ``F = tr(P)``.
    """
    n = A.shape[0]
    PAP = P @ A @ P.T
    D = float(np.linalg.norm(A - PAP, ord="fro") ** 2)
    fixed_points = int(np.sum(np.diag(P)))

    denom_s = n * (n - 1)
    denom_sprime = denom_s - fixed_points * (fixed_points - 1)

    return {
        "D": D,
        "S": D / denom_s,
        "S_prime": D / denom_sprime if denom_sprime > 0 else REJECT_SCORE,
        "fixed_points": fixed_points,
        "n": n,
    }


def node_symmetry(A: np.ndarray, P: np.ndarray) -> Dict[str, np.ndarray]:
    """Exact per-node decomposition of S', i.e. *where* the symmetry fails.

    ``S'`` is a single number per graph, which is all a ranking needs and far
    less than a connectome carries: two subjects with the same S' can fail on
    completely different regions. The split below is an identity, not an
    attribution heuristic --

        d_i     = sum_j (A - PAP^T)[i, j]^2          so  sum_i d_i     = D
        denom_i = (n - 1) - [sigma(i) = i] * (F - 1) so  sum_i denom_i = n(n-1) - F(F-1)
        S'_i    = d_i / denom_i

    -- and both sums are asserted here rather than trusted, because the
    denominator's fixed-point term is the part that is easy to get wrong: a
    fixed point removes ``F-1`` pairs from the *global* denominator, and
    charging that to the fixed node itself is what makes the sum close.

    S' is then the ``denom``-weighted mean of ``S'_i``, never the plain mean:
    the unweighted mean over-counts fixed nodes, whose denominator is smaller.

    Returns ``{"d", "denom", "s_prime_node"}``, each of length n.
    """
    A = np.asarray(A, dtype=float)
    P = np.asarray(P, dtype=float)
    n = A.shape[0]

    residual = A - P @ A @ P.T
    d = np.sum(residual ** 2, axis=1)

    fixed = np.diag(P) > 0
    F = int(fixed.sum())
    denom = np.full(n, n - 1, dtype=float)
    denom[fixed] -= (F - 1)

    D = float(np.linalg.norm(residual, ord="fro") ** 2)
    if not np.isclose(d.sum(), D, rtol=0, atol=1e-9 * max(1.0, D)):
        raise AssertionError(f"node defects sum to {d.sum()}, not D = {D}")
    expected = n * (n - 1) - F * (F - 1)
    if not np.isclose(denom.sum(), expected):
        raise AssertionError(f"node denominators sum to {denom.sum()}, "
                             f"not n(n-1) - F(F-1) = {expected}")

    # denom_i <= 0 is reachable only at F = n (the identity), where S' itself is
    # undefined and the callers already reject; report the sentinel per node
    # rather than divide, so a degenerate solution is visible instead of nan.
    with np.errstate(divide="ignore", invalid="ignore"):
        s_prime_node = np.where(denom > 0, d / denom, REJECT_SCORE)

    return {"d": d, "denom": denom, "s_prime_node": s_prime_node}


def objective(A: np.ndarray, P: np.ndarray, metric: str = "sprime") -> float:
    """Value to minimise over the feasible set ``F <= n-2``.

    The bound excludes the identity and nothing else: with ``B = A`` the identity
    is a global optimum with ``D = 0``, so an unbounded search converges to it.
    ``n-2`` is the bound the annealing (``src/annealing/sa.py``) and tabu
    (``src/tabu/tabu.py``) families enforce, so the population methods search the
    same set.

    This does not match ``scripts/hyperopt_common.py``, which rejects at
    ``F > n/2``. That cutoff is a tuning device and stays there: applying it here
    would make it a live constraint inside the optimiser for the population
    family alone, which is what made PSO saturate at F = 34 and DE at exactly
    F = n/2 in the stopping sweeps.
    """
    m = symmetry_metrics(A, P)
    if m["fixed_points"] > m["n"] - 2:
        return REJECT_SCORE
    if metric == "s":
        return m["S"]
    if metric == "sprime":
        return m["S_prime"]
    raise ValueError(f"unknown metric {metric!r}, expected 's' or 'sprime'")


def hungarian_decode(X: np.ndarray) -> np.ndarray:
    """Round a continuous score matrix to the permutation maximising its total.

    Used wherever a method carries a real-valued relaxation and has to commit to
    a permutation. This replaces the greedy "take the largest remaining entry"
    rule the first PSO used: greedy is a heuristic for the same assignment
    problem that ``linear_sum_assignment`` solves exactly, at the same
    asymptotic cost in practice, so the greedy version simply threw away
    solution quality for nothing.
    """
    row, col = linear_sum_assignment(-np.asarray(X, dtype=float))
    P = np.zeros(X.shape, dtype=float)
    P[row, col] = 1.0
    return P


def hungarian_decode_feasible(X: np.ndarray) -> np.ndarray:
    """``hungarian_decode``, retried with the diagonal forbidden if it collapses.

    A relaxation that has drifted toward the identity rounds to a permutation
    with ``F > n-2``, which is outside the feasible set every reported method
    searches -- and under ``B = A`` that is not a rare accident but the global
    optimum of the unbounded objective. Forbidding the diagonal on the retry
    gives an ``F = 0`` assignment, which is always feasible, so the caller
    always receives a permutation it is allowed to score.

    The retry is conditional rather than unconditional so that genuine fixed
    points survive: a relaxation that legitimately wants to fix a few nodes is
    left alone, and only one that wants to fix all but one is overruled.
    """
    P = hungarian_decode(X)
    n = X.shape[0]
    if int(round(float(np.trace(P)))) <= n - 2:
        return P
    Y = np.array(X, dtype=float, copy=True)
    np.fill_diagonal(Y, float(np.min(Y)) - 1.0)
    return hungarian_decode(Y)


def relabel(A: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``A`` with node ``k`` of the result being node ``q[k]`` of the input.

    The swarm methods run on a randomly relabelled graph because their clipped
    relaxation saturates at 0 and 1, and ``linear_sum_assignment`` breaks the
    resulting ties by index: it returns near-identity assignments whose swaps pair
    *adjacent labels*. On a graph whose labels carry structure that is a prior,
    not a search -- on the interleaved AAL order an adjacent-label swap is exactly
    the hemispheric mirror. Relabelling per restart makes the tie-break random.
    """
    return A[np.ix_(q, q)]


def unrelabel(P: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Map a permutation found on ``relabel(A, q)`` back to ``A``'s labels."""
    out = np.zeros_like(P)
    out[np.ix_(q, q)] = P
    return out


def permutation_matrix(perm: np.ndarray, n: int) -> np.ndarray:
    """Permutation vector -> matrix, with ``P[i, perm[i]] = 1``."""
    P = np.zeros((n, n), dtype=float)
    P[np.arange(n), np.asarray(perm, dtype=int)] = 1.0
    return P


def centrality_similarity(
    A: np.ndarray,
    centrality_type: str = "eigenvector",
    division_constant: float = 1.0,
) -> np.ndarray:
    """``M[i, j] = 1 / (division_constant + |c_i - c_j|)`` for a node centrality c.

    The same construction the annealing and GA families use to bias moves toward
    structurally similar nodes, so the guided variants of PSO and DE are guided
    by the same quantity.

    The diagonal is set to a large difference rather than zero: mapping a node
    to itself is a fixed point, which the objective already penalises, so the
    guidance should not additionally reward it.
    """
    import networkx as nx

    if centrality_type not in CENTRALITY_TYPES:
        raise ValueError(
            f"unknown centrality {centrality_type!r}, expected one of {CENTRALITY_TYPES}"
        )

    G = nx.from_numpy_array(A)
    if centrality_type == "eigenvector":
        # The power-iteration form fails to converge on some of the sparser
        # LRM graphs; the dense solver is the documented fallback, applied per
        # connected component because 246 graphs in the dataset are legitimately
        # disconnected. See src/utils/centrality.py.
        centrality = eigenvector_centrality_safe(G)
    elif centrality_type == "betweenness":
        centrality = nx.betweenness_centrality(G)
    elif centrality_type == "degree":
        centrality = nx.degree_centrality(G)
    else:
        centrality = nx.clustering(G)

    n = A.shape[0]
    values = np.array([centrality[i] for i in range(n)], dtype=float)
    diff = np.abs(values.reshape(-1, 1) - values.reshape(1, -1))
    np.fill_diagonal(diff, 1e4)
    return 1.0 / (division_constant + diff)


#: How a guided arm may combine the four centrality measures. Searched as a
#: categorical by every guided arm; see ``guidance_schedule``.
GUIDANCE_BLENDS = ("all", "mixture")


def blend_similarity(
    A: np.ndarray,
    weights: Dict[str, float],
    division_constant: float = 1.0,
    builder: Optional[Callable] = None,
) -> np.ndarray:
    """A weighted blend of the four ``centrality_similarity`` matrices.

    The four measures live on incomparable scales -- betweenness and clustering
    are not commensurate with degree -- so a weighted average of the raw
    centrality values would be dominated by whichever happens to have the
    largest spread. Each matrix is therefore rescaled to unit mean before
    blending, which makes the weights a statement about how much each notion of
    structural similarity contributes and nothing else.

    Weights are taken as given and normalised here, so a caller may hand over
    unnormalised suggestions and never has to satisfy a simplex constraint. A
    simplex vertex reproduces that measure's own matrix up to the unit-mean
    rescale, which is what makes the mixture space strictly contain the
    single-centrality space it replaces.

    ``builder(A, centrality_type, division_constant)`` defaults to
    ``centrality_similarity`` but is the hook by which a family blends *its own*
    matrices: annealing's convention rewards a fixed point on the diagonal and
    tabu's forbids it, and a blend has to inherit whichever convention the arm it
    guides was measured under. Only the policy above is shared; see
    ``guidance_schedule``.
    """
    if builder is None:
        builder = centrality_similarity
    w = np.array(
        [max(0.0, float((weights or {}).get(c, 0.0))) for c in CENTRALITY_TYPES]
    )
    if w.sum() <= 0:
        w = np.ones(len(CENTRALITY_TYPES))
    w /= w.sum()

    M = np.zeros((A.shape[0], A.shape[0]), dtype=float)
    for weight, centrality_type in zip(w, CENTRALITY_TYPES):
        if weight == 0.0:
            continue
        Mk = builder(A, centrality_type, division_constant)
        M += weight * (Mk / Mk.mean())
    return M


def guidance_schedule(blend, n_runs: int, weights: Optional[Dict] = None) -> list:
    """Which guidance each of ``n_runs`` restarts uses.

    Returns one ``(centrality_type, weights)`` entry per restart:

    * ``"all"`` -- the four measures cycled across the restarts, each entry
      ``(measure, None)``. This is SGSA's and SGTS's existing convention.
    * ``"mixture"`` -- ``("mixture", weights)`` repeated, so every restart is
      guided by the same blended matrix and the restarts differ only in their
      seed, as an unguided arm's do.
    * a single measure name -- that measure repeated, which is what a pickle
      from a pre-blend search resolves to.

    Either way the arm spends exactly ``n_runs`` restarts. That is the point of
    routing every family through one function: if ``"all"`` multiplied the
    restart count instead of dividing it, the search would prefer that mode for
    having been handed four times the compute, and the guided/unguided ablation
    would compare budgets rather than guidance.

    Only the *policy* is shared. Building the matrix stays each family's own
    business, because the families do not agree on its convention -- tabu zeroes
    the diagonal, ``centrality_similarity`` sets it from a 1e4 difference, and
    PSO min-max rescales afterwards. Forcing one convention would silently
    change three arms' guidance semantics for no gain.
    """
    if n_runs < 1:
        raise ValueError(f"n_runs must be >= 1, got {n_runs}")
    if blend == "mixture":
        return [("mixture", weights)] * n_runs
    if blend == "all":
        return [
            (CENTRALITY_TYPES[i % len(CENTRALITY_TYPES)], None) for i in range(n_runs)
        ]
    if blend in CENTRALITY_TYPES:
        return [(blend, None)] * n_runs
    raise ValueError(
        f"unknown guidance blend {blend!r}, expected one of "
        f"{GUIDANCE_BLENDS + CENTRALITY_TYPES}"
    )


def guidance_matrices(
    A: np.ndarray,
    blend,
    n_runs: int,
    weights: Optional[Dict] = None,
    division_constant: float = 1.0,
    builder: Optional[Callable] = None,
) -> list:
    """``guidance_schedule`` resolved to one similarity matrix per restart.

    ``builder`` is the family's own matrix construction and defaults to the house
    ``centrality_similarity``, which QSA, PSO and DE use; annealing passes its
    own, whose diagonal differs, and tabu calls ``guidance_schedule`` directly.

    Every matrix is returned at unit mean, single measures included. Not all
    consumers are scale-invariant -- SGSA compares similarity differences against
    an absolute floor (``probability_constant``) and SGTS against
    ``bias_strength`` -- so a raw single-measure matrix and a blended one, which
    is unit-mean by construction, would be different guidance *strengths* as well
    as different guidance. Normalising both makes the mode a choice about shape
    alone, and makes a mixture at a simplex vertex reproduce that measure's own
    guidance exactly, which is what makes the searched blend strictly contain the
    single-centrality space it replaced.

    Each distinct measure is computed once and shared across the restarts that
    ask for it: betweenness is O(nm) and would otherwise be recomputed per run
    for no gain, since the matrix depends only on the graph. ``"mixture"`` caches
    under one key because the schedule hands every restart the same weights --
    the restarts of a mixture differ in their seed, not in their guidance.
    """
    if builder is None:
        builder = centrality_similarity
    cache: Dict[str, np.ndarray] = {}
    matrices = []
    for centrality_type, run_weights in guidance_schedule(blend, n_runs, weights):
        if centrality_type not in cache:
            if centrality_type == "mixture":
                M = blend_similarity(A, run_weights, division_constant, builder)
            else:
                M = builder(A, centrality_type, division_constant)
                M = M / M.mean()
            cache[centrality_type] = M
        matrices.append(cache[centrality_type])
    return matrices


def mixture_weights(params: Dict) -> Optional[Dict[str, float]]:
    """The mixture weights out of a tuned pickle, however the tuner recorded them.

    ``resolved_params`` carries a ``weights`` dict; a study finalised before that
    attribute existed carries the four flat ``w_{centrality}`` keys instead. A
    mixture configuration with neither is refused rather than run: the arm would
    fall back to uniform weights and quietly evaluate a configuration the search
    never selected. Shared by all five guided runners so that the refusal is not
    one runner's private diligence.
    """
    if params.get("weights"):
        return params["weights"]
    flat = {c: params[f"w_{c}"] for c in CENTRALITY_TYPES if f"w_{c}" in params}
    blend = params.get("guidance_blend", params.get("centrality_type"))
    if blend == "mixture" and not flat:
        raise SystemExit(
            "guidance blend is 'mixture' but best_params.pkl carries no weights "
            "-- re-run scripts/hyperopt_finalize.py against a study whose trials "
            "recorded resolved_params"
        )
    return flat or None


#: Fixed points allowed before a solution counts as degenerate, as a fraction of
#: n. The single definition -- ``scripts/hyperopt_common`` imports it rather than
#: restating it, since a method that returns a solution its own search calls
#: infeasible is worse than either rule alone.
#:
#: 0.25, off the measured regime: at each arm's interim best configuration the
#: max F/n over the training graphs was 0.200 for SA and SGSA, 0.050 for QSA and
#: 0.020 for SGQSA, while plain TS averaged 0.151 with seven graphs pinned at
#: exactly n/2. The cap rejects nothing from the four honest arms and 18/84 (TS)
#: and 10/84 (SGTS) from the tabu ones, so it separates the regimes rather than
#: splitting any of them.
#:
#: ``SYM_COLLAPSE_FRACTION`` overrides it for one run, read once at import so the
#: GA's spawned island workers inherit it. It exists for the public benchmark
#: networks, whose exact automorphisms are near-identity -- a single jazz twin
#: swap has F/n = 0.990 -- so 0.25 forbids every automorphism they have. Setting
#: it to 1.0 gives ``fp = n-2``, excluding the identity and nothing else. Only
#: the TS family exposes ``--max-fixed-points``; this is how SA and the GA reach
#: the same arm.
COLLAPSE_FRACTION = float(os.environ.get("SYM_COLLAPSE_FRACTION", "") or 0.25)


def max_fixed_points(n: int) -> int:
    """Largest F a solution on ``n`` nodes may have and still be admissible.

    The search-space form of ``COLLAPSE_FRACTION``. ``annealing`` and
    ``robust_tabu`` both take an ``fp`` cap, so passing this makes admissibility
    a property of the space the optimiser moves in rather than a post-hoc
    verdict. Equal by construction to the largest F carrying zero
    ``hyperopt_common.collapse_violation``, so that constraint stays a no-op
    backstop for the methods with no such knob (QSA, BASIN, PSO, DE).

    Cost: on the six training graphs whose twin nodes give an exact automorphism
    at F = n-2, a capped search cannot reach it. The ``score == 0`` exemption in
    ``restart_key`` and ``collapse_violation`` still admits such a solution from
    an uncapped arm (``SYM_COLLAPSE_FRACTION=1.0``). ``n-2`` bounds the result
    either way, since with ``B = A`` the identity is a global optimum of the raw
    cost.
    """
    return min(int(COLLAPSE_FRACTION * n), n - 2)


def restart_key(score: float, fixed_points: int, n: int) -> Tuple[int, float]:
    """Sort key selecting among the independent restarts of one method.

    Non-degenerate restarts (``F <= n/2``) come first, and only then does the
    score decide. Plain best-of-``n_runs`` by S' is not merely neutral here but
    actively harmful: with ``B = A`` a near-identity has small D and therefore
    small S', so the lowest-scoring restart is often the collapsed one, and
    adding restarts makes a degenerate answer *more* likely rather than less.

    The fallback is implicit -- when every restart is degenerate the first
    element ties at 1 and the score decides, so a method that cannot avoid the
    collapse still returns its best attempt rather than nothing. That case is
    what the trial constraint in ``hyperopt_common`` then reports.

    A score of zero is exempt from the fixed-point test. ``score`` is S' here in
    every caller, and S' = 0 iff D = 0 iff the permutation is an exact
    automorphism -- a perfect solution, and the global optimum, whatever its
    fixed-point count. Six of the sixty training graphs carry twin nodes whose
    transposition is exactly that, with F = n-2 (see
    ``hyperopt_common.collapse_violation`` and
    ``scripts/preflight_collapse_criterion.py``), so without the exemption the
    inner selection would discard the best answer available on those graphs.
    The two feasibility tests must agree, or a method would return a solution
    its own search rejects.

    Applied identically in tuning and at evaluation: this is part of what the
    method *is*, not a tuning-time filter, and it alters no reported score.
    See ``docs/selection_protocol.md`` section 2.
    """
    degenerate = fixed_points > COLLAPSE_FRACTION * n and score > 0
    return (1 if degenerate else 0, score)


def multi_restart(
    factory: Callable[[Optional[int], int], "object"],
    n_runs: int = 3,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> Tuple[np.ndarray, float, int]:
    """Best non-degenerate of ``n_runs`` independent runs; see ``restart_key``.

    ``factory`` takes a per-run seed and the run's index, and returns an
    optimiser exposing ``optimize() -> (P, score, fixed_points)``. Restart seeds
    are drawn from a generator seeded once, so the whole restart sequence is
    reproducible from a single number.

    The index is what lets a guided arm give each restart its own guidance --
    ``"all"`` cycles the four centrality measures across the restarts. Passing it
    explicitly rather than letting the factory close over a counter keeps the
    guidance a function of the run number, so the same seed and the same schedule
    reproduce the same four runs whatever order they are built in.
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
        seeds = [int(s) for s in rng.integers(0, 2**32 - 1, size=n_runs)]
    else:
        seeds = [None] * n_runs

    best_perm, best_score, best_fp, best_key = None, float("inf"), 0, None
    for i, run_seed in enumerate(seeds):
        P, score, fp = factory(run_seed, i).optimize()
        if verbose:
            print(f"  run {i + 1}/{n_runs}: {score:.6f} (F={fp})")
        key = restart_key(score, fp, P.shape[0])
        if best_key is None or key < best_key:
            best_perm, best_score, best_fp, best_key = P, score, fp, key

    return best_perm, best_score, best_fp
