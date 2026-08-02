"""Ant colony optimisation for approximate graph symmetry.

Each ant builds a permutation one node at a time: it visits the nodes in a random
order and, for node ``i``, samples an image ``j`` from those still unclaimed with
probability proportional to ``tau[i, j]**alpha * eta[i, j]**beta``. Pheromone
``tau`` accumulates over iterations; the heuristic ``eta`` is fixed. The unguided
colony uses no heuristic (``eta = 1``); the guided colony (see ``aco_centrality``)
sets ``eta`` to the centrality-similarity matrix. That is the only difference
between the two.

This is a rewrite. The previous implementation returned worse-than-random
solutions in 0.08 s, for four reasons:

1. ``no_improve_count`` was incremented once per *ant* rather than once per
   iteration, so a 20-ant colony blew through ``patience=20`` in a single
   iteration.
2. The pheromone update added ``delta_tau = 1/(1 + score) ~ 0.9`` to every cell
   any ant visited, then clipped to ``10 * tau_0``, which at n = 20 is 0.1. Every
   visited cell therefore pinned to the ceiling on the first iteration and the
   pheromone carried no ranking at all.
3. The constructor took no ``beta`` -- it derived ``beta = 1 - alpha``, so the
   ``alpha = 1.0`` the runner passed gave ``beta = 0``, raising the heuristic to
   the power zero and switching the guidance off. The runner's ``beta`` argument
   raised ``TypeError``.
4. Construction rebuilt an ``|rows| x |cols|`` probability table at each of the n
   steps, making it O(n^3) per ant.

The update rule is now MAX-MIN Ant System (Stützle & Hoos, 2000): only the best
ant of an iteration deposits, and the pheromone is held inside explicit
``[tau_min, tau_max]`` bounds derived from the incumbent score. MMAS is the
standard fix for exactly the stagnation the old saturating update caused, and it
keeps a non-zero selection probability on every pair indefinitely.

Scoring is the fixed-point-normalised S' with the ``F > n/2`` rejection, shared
with PSO, DE and the tuning harness via ``src.utils.objective``.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.utils.objective import (  # noqa: E402
    multi_restart,
    objective,
    permutation_matrix,
)


class AntColonyOptimizer:
    """MAX-MIN Ant System over permutations.

    Parameters
    ----------
    A : adjacency matrix.
    n_ants : ants per iteration.
    alpha, beta : exponents on the pheromone and the heuristic.
    rho : evaporation rate.
    centrality_weight : weight of the centrality heuristic. ``0.0`` leaves
        ``eta = 1`` (no heuristic), which is the unguided colony; the guided
        variant sets it positive. This is the *only* structural difference
        between the two arms.
    centrality_type, centrality_division_constant : define the heuristic
        (ignored when ``centrality_weight == 0``).
    max_iter, patience : iteration budget and the number of iterations without
        an improvement in the incumbent before stopping. Counted per iteration.
    metric : ``'sprime'`` (the reported objective) or ``'s'``.
    """

    def __init__(
        self,
        A: np.ndarray,
        n_ants: int = 50,
        alpha: float = 1.0,
        beta: float = 2.0,
        rho: float = 0.1,
        centrality_weight: float = 0.0,
        centrality_type: str = "eigenvector",
        centrality_division_constant: float = 1.0,
        max_iter: int = 2000,
        patience: int = 500,
        metric: str = "sprime",
        verbose: bool = False,
        seed: Optional[int] = None,
    ):
        self.A = np.asarray(A, dtype=float)
        self.n = self.A.shape[0]
        self.n_ants = n_ants
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.max_iter = max_iter
        self.patience = patience
        self.metric = metric
        self.verbose = verbose
        self.rng = np.random.default_rng(seed)

        if centrality_weight > 0.0:
            from src.utils.objective import centrality_similarity

            M = centrality_similarity(
                self.A, centrality_type, centrality_division_constant
            )
            # Rescaled to (0, 1] so that `beta` alone controls how sharply the
            # heuristic discriminates, independent of the raw centrality spread.
            M = (M - M.min()) / (M.max() - M.min() + 1e-12)
            self.eta = (1e-6 + M) ** centrality_weight
        else:
            self.eta = np.ones((self.n, self.n))

    def _construct(self, attract: np.ndarray) -> np.ndarray:
        """One ant's permutation. O(n^2): each node is assigned in one pass."""
        n = self.n
        perm = np.empty(n, dtype=int)
        available = np.ones(n, dtype=bool)
        for i in self.rng.permutation(n):
            w = attract[i] * available
            total = w.sum()
            if total <= 0.0:
                # Every remaining pair has underflowed to zero weight; fall back
                # to a uniform draw so the ant still returns a valid permutation.
                choices = np.flatnonzero(available)
                j = int(self.rng.choice(choices))
            else:
                j = int(self.rng.choice(n, p=w / total))
            perm[i] = j
            available[j] = False
        return perm

    def optimize(self) -> Tuple[np.ndarray, float, int]:
        n = self.n

        # tau_0 is set to the MMAS ceiling so the first iterations explore
        # near-uniformly and the colony converges downward rather than upward.
        best_score = float("inf")
        tau_max = 1.0
        tau_min = tau_max / (2.0 * n)
        tau = np.full((n, n), tau_max)

        best_perm = None
        no_improve = 0
        eta_beta = self.eta**self.beta

        for it in range(self.max_iter):
            attract = (tau**self.alpha) * eta_beta

            iter_best_perm, iter_best_score = None, float("inf")
            for _ in range(self.n_ants):
                perm = self._construct(attract)
                score = objective(self.A, permutation_matrix(perm, n), self.metric)
                if score < iter_best_score:
                    iter_best_perm, iter_best_score = perm, score

            improved = iter_best_score < best_score
            if improved:
                best_perm, best_score = iter_best_perm, iter_best_score
                # Bounds track the incumbent, as in MMAS.
                tau_max = 1.0 / (self.rho * max(best_score, 1e-12))
                tau_min = tau_max / (2.0 * n)

            tau *= 1.0 - self.rho
            # Only the iteration best deposits. Depositing for every ant is what
            # flattened the old pheromone matrix into a constant.
            tau[np.arange(n), iter_best_perm] += 1.0 / max(iter_best_score, 1e-12)
            np.clip(tau, tau_min, tau_max, out=tau)

            no_improve = 0 if improved else no_improve + 1
            if self.verbose and it % 25 == 0:
                print(f"  iter {it}: best={best_score:.6f} (stall {no_improve})")
            if no_improve >= self.patience:
                break

        P = permutation_matrix(best_perm, n)
        return P, best_score, int(np.trace(P))


def optimize_multiple_runs(
    A: np.ndarray,
    n_runs: int = 3,
    seed: Optional[int] = None,
    verbose: bool = False,
    **kwargs,
) -> Tuple[np.ndarray, float, int]:
    """Best of ``n_runs`` independent colonies. Returns ``(P, score, fixed_points)``."""
    return multi_restart(
        lambda s, _i: AntColonyOptimizer(A, seed=s, verbose=verbose, **kwargs),
        n_runs=n_runs,
        seed=seed,
        verbose=verbose,
    )
