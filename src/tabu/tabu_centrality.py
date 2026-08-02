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

import networkx as nx
import numpy as np

from .tabu import robust_tabu
from ..utils.objective import blend_similarity, guidance_matrices, restart_key

CENTRALITIES = ("eigenvector", "betweenness", "degree", "clustering")


def centrality_values(A, centrality_type):
    """The same four measures, computed the same way, as SGSA uses."""
    G = nx.from_numpy_array(np.asarray(A))
    if centrality_type == "betweenness":
        c = nx.betweenness_centrality(G)
    elif centrality_type == "degree":
        c = nx.degree_centrality(G)
    elif centrality_type == "clustering":
        c = nx.clustering(G)
    else:
        if centrality_type != "eigenvector":
            raise ValueError(f"unknown centrality type {centrality_type!r}")
        try:
            c = nx.eigenvector_centrality(G, max_iter=1000)
        except nx.PowerIterationFailedConvergence:
            c = nx.eigenvector_centrality_numpy(G)
    return np.array([c[i] for i in range(len(c))], dtype=float)


def similarity_matrix(A, centrality_type="eigenvector", beta=0.1):
    """M[i,j] = 1 / (beta + |c_i - c_j|) off the diagonal, 0 on it.

    The diagonal must be masked, and until 2026-08-02 it was not. A node is
    perfectly centrality-similar to itself, so the unmasked M[i,i] = 1/beta is
    the largest entry in the whole matrix -- and `make_gain` is

        gain[u,v] = M[u,s(v)] + M[v,s(u)] - M[u,s(u)] - M[v,s(v)]

    so both halves then pull the same way: a swap that *creates* a fixed point
    collects the maximum available reward and sorts to the top of the candidate
    list, while one that *breaks* an existing fixed point pays the maximum
    available penalty and sorts to the bottom. Guidance became an explicit
    identity attractor applied on every iteration, which is the degeneracy this
    whole search is trying to avoid. Measured cost: at a pinned 1360-iteration
    budget SGTS's median collapse violation was 0.168 against plain TS's 0.065,
    2.6x worse, while its S' improved -- it was buying score with fixed points.

    `src/utils/objective.py` has always masked (`np.fill_diagonal(diff, 1e4)`,
    giving M[i,i] ~ 1e-4), which is what SGSA and the guided PSO and DE arms use;
    the tabu arm was the only guided method missing it, despite the docstring
    here previously claiming equivalence with `sa_eigenvector_two_step.py`.
    Exactly 0 rather than 1e-4 because the intent is "never reward a self-map",
    and a hair above zero only obscures that.

    The mask propagates to `mixture_similarity`, which blends matrices produced
    here, so its diagonal is zero too.
    """
    c = centrality_values(A, centrality_type)
    M = 1.0 / (beta + np.abs(c[:, None] - c[None, :]))
    np.fill_diagonal(M, 0.0)
    return M


def mixture_similarity(A, weights, beta=0.1):
    """A weighted blend of the four similarity matrices.

    The four centralities live on incomparable scales -- betweenness and
    clustering are not commensurate with degree -- so a weighted average of the
    raw values would be dominated by whichever happens to have the largest
    spread. Each M_k is therefore rescaled to unit mean before blending, which
    makes the weights a statement about how much each notion of structural
    similarity contributes and nothing else.

    The blend is taken over the similarity matrices rather than the centrality
    vectors because `make_guidance`'s gain is linear in M: the gain under a
    mixture is exactly the same mixture of the per-centrality gains, so a weight
    of 1 on one centrality reproduces that centrality's guidance exactly.

    The blending itself is `src.utils.objective.blend_similarity`, which every
    guided arm shares; this is that policy applied to tabu's own zero-diagonal
    matrices. It was a second copy of the same eight lines until 2026-08-02, and
    the shared version is where the two would otherwise drift apart.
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
