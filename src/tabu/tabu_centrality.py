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
    """M[i,j] = 1 / (beta + |c_i - c_j|), as in `sa_eigenvector_two_step.py`."""
    c = centrality_values(A, centrality_type)
    return 1.0 / (beta + np.abs(c[:, None] - c[None, :]))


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
    """
    w = np.array([max(0.0, float(weights.get(c, 0.0))) for c in CENTRALITIES])
    if w.sum() <= 0:
        w = np.ones(len(CENTRALITIES))
    w /= w.sum()

    M = np.zeros((A.shape[0], A.shape[0]), dtype=float)
    for weight, centrality_type in zip(w, CENTRALITIES):
        if weight == 0.0:
            continue
        Mk = similarity_matrix(A, centrality_type, beta)
        M += weight * (Mk / Mk.mean())
    return M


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

    if centrality_type == "all":
        per_run = max(1, runs // len(CENTRALITIES))
        best = None
        totals = {"iterations_used": 0, "iterations_offered": 0}
        for i, ct in enumerate(CENTRALITIES):
            arm_stats = {}
            M = similarity_matrix(A, ct, beta)
            # Distinct seeds per centrality: identical streams would make the
            # four arms differ only in their guidance, which sounds tidy but
            # makes the best-of-four a smaller sample than SGSA's.
            state, s_prime = robust_tabu(
                A, runs=per_run, seed=None if seed is None else seed + i,
                stats=arm_stats, **arms(M), **common)
            for k in totals:
                totals[k] += arm_stats.get(k, 0)
            if best is None or s_prime < best[1]:
                best = (state, s_prime)
        if stats is not None:
            stats.update(totals)
        return best

    if centrality_type == "mixture":
        M = mixture_similarity(A, weights or {}, beta)
    else:
        M = similarity_matrix(A, centrality_type, beta)
    return robust_tabu(A, runs=runs, seed=seed, stats=stats, **arms(M), **common)
