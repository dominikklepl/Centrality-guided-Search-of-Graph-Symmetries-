"""Scoring, decoding and restart machinery shared by the population metaheuristics.

PSO, ACO and DE all need the same four things: the symmetry scores, a rounding
from a continuous matrix to a permutation, the centrality-similarity matrix that
defines the guided variants, and a best-of-``n_runs`` wrapper. Sharing one
definition is not only tidier -- it is what makes the guided/unguided ablation
interpretable, because a guided variant may then differ from its unguided
counterpart *only* in the guidance (see compute-08). Anything else -- feasible
set, decoding, restart budget -- would be a confound.

``symmetry_metrics`` mirrors ``scripts/hyperopt_common.py`` term for term, so a
method tuned through the shared Optuna plumbing is scored on exactly the
quantity the annealing, GA, QSA and BASIN families are scored on. ``objective``
mirrors it in the metric and diverges in the feasible set, by design -- see its
docstring. ``tests/test_objective_matches_hyperopt.py`` asserts both the
agreement and the intended divergence rather than trusting the comment;
hyperopt_common is not imported directly because ``src/`` importing from
``scripts/`` inverts the dependency.
"""

from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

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


def objective(A: np.ndarray, P: np.ndarray, metric: str = "sprime") -> float:
    """Value to minimise over the feasible set ``F <= n-2``.

    The bound excludes the identity and nothing else, which is the least it can
    do and still leave a problem: with ``B = A`` the identity is a global
    optimum of the objective with ``D = 0``, so an unbounded search converges to
    it. ``n-2`` is the bound the annealing family enforces
    (``src/annealing/sa.py``) and the one the tabu family enforces
    (``src/tabu/tabu.py``), and matching it here is what makes the population
    methods search the same set rather than a smaller one.

    This deliberately no longer matches ``scripts/hyperopt_common.py``, which
    rejects at ``F > n/2``. That cutoff is a *tuning* device: it drives the
    search away from configurations that collapse toward the identity, and the
    decision of 2026-08-01 keeps it there and only there. Applying it here would
    make it a live constraint inside the optimiser for the population family
    alone -- which is what it used to be, and what made PSO saturate at F = 34
    and DE at exactly F = n/2 in the stopping sweeps.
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
    structurally similar nodes, so the guided variants of PSO, ACO and DE are
    guided by exactly the quantity the published guided methods use.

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
        # LRM graphs; the dense solver is the documented fallback.
        try:
            centrality = nx.eigenvector_centrality(G, max_iter=1000)
        except nx.PowerIterationFailedConvergence:
            centrality = nx.eigenvector_centrality_numpy(G)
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


def multi_restart(
    factory: Callable[[Optional[int]], "object"],
    n_runs: int = 3,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> Tuple[np.ndarray, float, int]:
    """Best of ``n_runs`` independent runs, selected on the reported objective.

    ``factory`` takes a per-run seed and returns an optimiser exposing
    ``optimize() -> (P, score, fixed_points)``. Restart seeds are drawn from a
    generator seeded once, so the whole restart sequence is reproducible from a
    single number.
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
        seeds = [int(s) for s in rng.integers(0, 2**32 - 1, size=n_runs)]
    else:
        seeds = [None] * n_runs

    best_perm, best_score, best_fp = None, float("inf"), 0
    for i, run_seed in enumerate(seeds):
        P, score, fp = factory(run_seed).optimize()
        if verbose:
            print(f"  run {i + 1}/{n_runs}: {score:.6f} (F={fp})")
        if score < best_score:
            best_perm, best_score, best_fp = P, score, fp

    return best_perm, best_score, best_fp
