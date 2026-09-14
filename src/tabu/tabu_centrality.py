"""SGTS -- centrality-guided robust taboo search.

The plain arm (`tabu.py`) scans the whole swap neighbourhood; this one scans only
the fraction of it that centrality guidance rates most promising. That is the
tabu analogue of what SGSA does to SA: SGSA turns the guidance into a proposal
distribution, and a tabu search has no proposal distribution to bias, so the
same quantity becomes a candidate-list restriction. It is also cheaper than the
full scan rather than more expensive, since the neighbourhood shrinks.

The guidance quantity is exactly SGSA's (`sa_eigenvector_two_step.py:move`).
With the similarity matrix

    M[i, j] = 1 / (beta + |c_i - c_j|)

for a centrality c, a swap of positions u and v is scored by how much it
improves the centrality agreement between each position and its image,

    gain(u, v) = M[u, sigma(v)] + M[v, sigma(u)] - M[u, sigma(u)] - M[v, sigma(v)]

and the `candidate_fraction` of pairs with the largest gain are the ones
scanned. Because the gain depends on the current permutation, the mask is
recomputed each iteration -- one O(n^2) expression plus a partition.

Setting `candidate_fraction=1.0` scans everything and so reduces exactly to the
plain arm; `tests/test_tabu.py` asserts that.
"""

import hashlib
import os

import networkx as nx
import numpy as np

from .tabu import robust_tabu
from ..utils.centrality import eigenvector_centrality_safe
from ..utils.objective import blend_similarity, guidance_matrices, restart_key

CENTRALITIES = ("eigenvector", "betweenness", "degree", "clustering")

#: What the guidance is allowed to know, for the ablation that answers "is the
#: centrality information doing the work?" without arguing about parameter
#: values. Every guided arm's tuned strength can look near-zero on its own
#: search scale and still matter -- SGQSA's does, because at a barycenter init an
#: arbitrarily small linear term decides which vertex Frank-Wolfe takes first --
#: so the strength is the wrong thing to read. Degrading the *information* while
#: holding the code path, the restart count, the budget and the random stream
#: fixed is the thing that is not open to interpretation.
#:
#:   real      the four measures as published
#:   shuffled  the same values on the wrong nodes: identical marginal
#:             distribution, identical M, only the node-structure association
#:             destroyed. A permutation rather than a fresh random draw so no
#:             scale-matching argument is needed -- the control cannot be
#:             dismissed as "the random matrix was the wrong size".
#:   uniform   every node equally central, so M is constant and the guidance
#:             carries nothing. This is the honest off arm: it still runs the
#:             guided code path with the guided restart count, which
#:             `candidate_fraction=1` does too, but which comparing against the
#:             *plain* arm does not.
#:   uniform_fp  as `uniform`, but keeping the zeroed diagonal. The gap between
#:             the two is the part of the guidance that is not centrality at
#:             all: with M[i,i] = 0 the gain penalises any swap that creates a
#:             fixed point and rewards one that breaks it, whatever the
#:             centralities say. The smoke run made this necessary -- mean F/n
#:             was 0.065 under `uniform` against 0.015 under `real`, so a
#:             three-arm design would have credited fixed-point repulsion to
#:             centrality.
GUIDANCE_CONTROLS = ("real", "shuffled", "uniform", "uniform_fp")
GUIDANCE_CONTROL = os.environ.get("SYM_GUIDANCE_CONTROL", "real").lower() or "real"
if GUIDANCE_CONTROL not in GUIDANCE_CONTROLS:
    raise SystemExit(
        f"SYM_GUIDANCE_CONTROL must be one of {GUIDANCE_CONTROLS}, "
        f"got {GUIDANCE_CONTROL!r}"
    )


def _shuffle_seed(A, centrality_type):
    """A seed that is a function of the graph and the measure, and nothing else.

    The guidance must stay a function of the graph alone: `guidance_matrices`
    caches one matrix per measure and hands it to every restart that asks, and
    `guided_tabu` decides whether to take its single-stream branch by comparing
    matrix identity. A per-call random shuffle would break both and would also
    make the control's own restarts differ from the real arm's in more than the
    information. Seeding per measure keeps the four shuffles independent, so the
    control does not accidentally preserve the correlation between them.
    """
    digest = hashlib.sha256(np.ascontiguousarray(A, dtype=np.float64).tobytes())
    digest.update(centrality_type.encode())
    return int.from_bytes(digest.digest()[:8], "little")


def centrality_values(A, centrality_type):
    """The same four measures, computed the same way, as SGSA uses.

    Degraded first by `SYM_GUIDANCE_CONTROL` when it is not `real`; see
    `GUIDANCE_CONTROLS`.
    """
    A = np.asarray(A)
    G = nx.from_numpy_array(A)
    if centrality_type == "betweenness":
        c = nx.betweenness_centrality(G)
    elif centrality_type == "degree":
        c = nx.degree_centrality(G)
    elif centrality_type == "clustering":
        c = nx.clustering(G)
    else:
        if centrality_type != "eigenvector":
            raise ValueError(f"unknown centrality type {centrality_type!r}")
        c = eigenvector_centrality_safe(G)
    values = np.array([c[i] for i in range(len(c))], dtype=float)

    if GUIDANCE_CONTROL == "shuffled":
        rng = np.random.default_rng(_shuffle_seed(A, centrality_type))
        values = values[rng.permutation(values.size)]
    elif GUIDANCE_CONTROL in ("uniform", "uniform_fp"):
        # Zeros, not the mean: only the *differences* are read, so any constant
        # gives the same matrix.
        values = np.zeros_like(values)
    return values


def similarity_matrix(A, centrality_type="eigenvector", beta=0.1):
    """M[i,j] = 1 / (beta + |c_i - c_j|) off the diagonal, 0 on it.

    The diagonal must be masked. A node is perfectly centrality-similar to
    itself, so an unmasked M[i,i] = 1/beta is the largest entry in the matrix --
    and `make_gain` is

        gain[u,v] = M[u,s(v)] + M[v,s(u)] - M[u,s(u)] - M[v,s(v)]

    so both halves would pull the same way: a swap that creates a fixed point
    collects the maximum reward and sorts to the top of the candidate list, one
    that breaks an existing fixed point pays the maximum penalty and sorts to the
    bottom, i.e. guidance becomes an identity attractor. Measured cost when it
    was unmasked: at a pinned 1360-iteration budget SGTS's median collapse
    violation was 0.168 against plain TS's 0.065 while its S' improved -- it was
    buying score with fixed points.

    `src/utils/objective.py` masks with `np.fill_diagonal(diff, 1e4)`, i.e.
    M[i,i] ~ 1e-4; exactly 0 here, since the intent is never to reward a
    self-map.

    The mask propagates to `mixture_similarity`, which blends matrices produced
    here, so its diagonal is zero too.
    """
    c = centrality_values(A, centrality_type)
    M = 1.0 / (beta + np.abs(c[:, None] - c[None, :]))
    if GUIDANCE_CONTROL == "uniform":
        # Left constant, diagonal included, which is the point of the arm. With
        # equal centralities a zeroed diagonal would make M[u, sigma(u)] 0 at a
        # fixed point and 1/beta elsewhere, turning `gain` into a pure
        # fixed-point repellent -- a strong signal, just not a centrality one.
        # A constant M is inert instead: `make_guidance` thresholds an all-equal
        # gain and keeps every pair, and `robust_tabu`'s bias is guarded by
        # `if sd > 0`, so both channels reduce to the plain scan while still
        # spending the guided arm's restarts and random draws.
        #
        # `uniform_fp` falls through to the masking below: the same flat matrix
        # with the zero diagonal, i.e. the fixed-point repulsion alone. The pair
        # brackets how much of the guided arm's advantage is centrality and how
        # much is that repulsion.
        return M
    np.fill_diagonal(M, 0.0)
    return M


def mixture_similarity(A, weights, beta=0.1):
    """A weighted blend of the four similarity matrices.

    The four centralities live on incomparable scales, so a weighted average of
    the raw values would be dominated by whichever has the largest spread. Each
    M_k is rescaled to unit mean before blending.

    The blend is taken over the similarity matrices rather than the centrality
    vectors because `make_guidance`'s gain is linear in M: the gain under a
    mixture is exactly the same mixture of the per-centrality gains, so a weight
    of 1 on one centrality reproduces that centrality's guidance exactly.

    The blending itself is `src.utils.objective.blend_similarity`, shared by
    every guided arm, applied here to tabu's zero-diagonal matrices.
    """
    return blend_similarity(
        np.asarray(A, dtype=float), weights, beta, builder=similarity_matrix
    )


def make_gain(M):
    """The centrality gain of every swap, as a function of the permutation.

    The same quantity `make_guidance` thresholds, returned unthresholded so it
    can bias the move ranking instead of cutting the scan. Kept as one shared
    expression so the two modes cannot drift apart in what "guidance" means.
    """
    n = M.shape[0]

    def gain(sigma):
        s = np.asarray(sigma)
        G = M[:, s]
        d = M[np.arange(n), s]
        # Bracketed for exact symmetry, as in `make_guidance`.
        return (G + G.T) - (d[:, None] + d[None, :])

    return gain


def make_guidance(M, candidate_fraction):
    """A per-iteration candidate mask keeping the best-scoring swaps."""
    n = M.shape[0]
    n_pairs = n * (n - 1) // 2
    keep = max(1, int(round(candidate_fraction * n_pairs)))
    if keep >= n_pairs:
        return None  # nothing is excluded, so do not pay for the mask

    iu = np.triu_indices(n, k=1)

    def guidance(sigma):
        s = np.asarray(sigma)
        G = M[:, s]                       # G[u, v] = M[u, sigma(v)]
        d = M[np.arange(n), s]            # d[u]    = M[u, sigma(u)]
        # Bracketed so that gain[u,v] and gain[v,u] are the same sum in the same
        # order: subtracting d twice in sequence is not symmetric in floating
        # point, and an asymmetric mask would make the scan direction-dependent.
        gain = (G + G.T) - (d[:, None] + d[None, :])
        vals = gain[iu]
        # `keep` largest gains; ties are kept together, so the mask can be a
        # little larger than requested, never smaller.
        threshold = np.partition(vals, n_pairs - keep)[n_pairs - keep]
        return gain >= threshold

    return guidance


def guided_tabu(A, iterations=10000, tenure_lo=0.9, tenure_hi=1.1, runs=1,
                centrality_type="eigenvector", beta=0.1, candidate_fraction=0.25,
                weights=None, fp=None, seed=None, patience=None, stats=None,
                guidance_mode="mask", bias_strength=0.0):
    """Robust taboo search with the neighbourhood restricted by centrality.

    `centrality_type` selects how the guidance is built:

    * one of `CENTRALITIES` -- that measure alone;
    * `"all"` -- the runs are split evenly across the four measures and the best
      result is returned. This is what SGSA does (`hyperopt_sa_centrality.py`
      pins `"all"` and `run_annealing_centrality.py` spends its four runs one per
      centrality), so it is what SGTS must do for the guided/unguided ablation to
      compare like with like across the two methods;
    * `"mixture"` -- a single guidance blended from all four, with `weights` a
      mapping from centrality name to a non-negative weight (see
      `mixture_similarity`).

    `guidance_mode` selects how the guidance acts on the search:

    * `"mask"` -- the candidate-list restriction described above;
    * `"bias"` -- the gain shifts the ranking of the scanned moves by
      `bias_strength` standard deviations of the candidate S', leaving the scan
      complete (see `tabu.robust_tabu`);
    * `"both"` -- restrict, then rank within what survives.

    The first was the only mode in the original SGTS, and tuning drove its
    `candidate_fraction` to 0.998 -- the search turned the guidance off, because
    restricting the neighbourhood of a taboo search duplicates work its tabu
    memory already does, and can only ever hide the best move. `"bias"` gives
    the same centrality information a way to act that the memory does not
    already cover: breaking ties among moves the objective ranks nearly equal.

    Returns `(best_state, best_sprime)`, the same contract as
    `tabu.robust_tabu` and `src/annealing/sa.py:annealing`.
    """
    if guidance_mode not in ("mask", "bias", "both"):
        raise ValueError(f"unknown guidance_mode {guidance_mode!r}")
    use_mask = guidance_mode in ("mask", "both")
    use_bias = guidance_mode in ("bias", "both")

    common = dict(iterations=iterations, tenure_lo=tenure_lo, tenure_hi=tenure_hi,
                  fp=fp, patience=patience,
                  bias_strength=bias_strength if use_bias else 0.0)

    def arms(M):
        """The two guidance channels for one similarity matrix."""
        return dict(
            guidance=make_guidance(M, candidate_fraction) if use_mask else None,
            bias=make_gain(M) if use_bias else None,
        )

    # One matrix per restart, from the shared schedule: under "all" the four
    # measures cycled across the restarts, under "mixture" the same blend every
    # time, and a single measure repeated if one is named. The construction is
    # tabu's own -- `similarity_matrix` above, zero on the diagonal -- because
    # the policy is shared but the convention is not.
    matrices = guidance_matrices(
        np.asarray(A, dtype=float), centrality_type, runs, weights, beta,
        builder=similarity_matrix,
    )

    # When every restart gets the same matrix -- a mixture, or a single named
    # measure -- the restarts are `robust_tabu`'s own, on one random stream, as
    # they have always been. Only a schedule that varies the guidance needs the
    # loop below, and it is entered exactly when the old code took its "all"
    # branch, so neither mode's random stream moves.
    if len({id(M) for M in matrices}) == 1:
        return robust_tabu(
            A, runs=runs, seed=seed, stats=stats, **arms(matrices[0]), **common
        )

    # One `robust_tabu` call per restart, so the modes cost exactly `runs`
    # restarts each and none of them can buy compute from another. The seeds
    # differ per restart: identical streams would make the arms differ only in
    # their guidance, which sounds tidy but makes the best-of-`runs` a smaller
    # sample than SGSA's.
    best, best_key = None, None
    totals = {"iterations_used": 0, "iterations_offered": 0}
    for i, M in enumerate(matrices):
        arm_stats = {}
        state, s_prime = robust_tabu(
            A, runs=1, seed=None if seed is None else seed + i,
            stats=arm_stats, **arms(M), **common)
        for k in totals:
            totals[k] += arm_stats.get(k, 0)
        # The cross-restart pick needs the same non-degenerate-first ordering
        # that robust_tabu applies within a restart -- otherwise a collapsed
        # restart's spuriously low S' wins here after being correctly rejected
        # there.
        fps = sum(1 for u, v in enumerate(state) if u == v)
        key = restart_key(s_prime, fps, A.shape[0])
        if best_key is None or key < best_key:
            best, best_key = (state, s_prime), key
    if stats is not None:
        stats.update(totals)
    return best
