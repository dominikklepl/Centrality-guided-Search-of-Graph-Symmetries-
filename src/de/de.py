"""Differential evolution for approximate graph symmetry.

An additional metaheuristic baseline alongside tabu search and memetic
algorithms.

The representation is deliberately identical to PSO's: a real-valued n x n matrix
relaxing the permutation, decoded by solving the assignment problem on it. DE and
PSO therefore differ only in how they generate new candidates -- DE by the
difference of two population members, PSO by velocity accumulation -- which makes
the comparison between them a comparison of search operators rather than of
encodings. The scoring, decoding and feasible set come from
``src.utils.objective``, shared with every other method in the study.

The scheme is DE/rand/1/bin: a mutant is formed from three distinct random
members as ``x_r1 + F (x_r2 - x_r3)``, crossed with the target under binomial
crossover at rate ``CR``, and accepted only if it scores at least as well. The
guided variant (see ``de_centrality``) adds a fourth term pulling the mutant
toward centrality-similar assignments, mirroring PSO's guidance term so the two
guided methods are guided in the same way.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.utils.objective import (  # noqa: E402
    centrality_similarity,
    hungarian_decode,
    relabel,
    unrelabel,
    multi_restart,
    objective,
)


class DifferentialEvolution:
    """DE/rand/1/bin over relaxed permutation matrices.

    Parameters
    ----------
    A : adjacency matrix.
    pop_size : population size.
    F : differential weight applied to ``x_r2 - x_r3``.
    CR : crossover rate; the probability that a coordinate is taken from the
        mutant rather than the target.
    centrality_weight : weight of the pull toward centrality-similar
        assignments. ``0.0`` disables it and the similarity matrix is then never
        computed. This is the *only* difference between this class and the
        guided variant.
    centrality_type, centrality_division_constant : define the similarity matrix
        (ignored when ``centrality_weight == 0``).
    max_iter, patience : generation budget and generations without an
        improvement in the incumbent before stopping.
    metric : ``'sprime'`` (the reported objective) or ``'s'``.
    """

    def __init__(
        self,
        A: np.ndarray,
        pop_size: int = 50,
        F: float = 0.5,
        CR: float = 0.9,
        centrality_weight: float = 0.0,
        centrality_type: str = "eigenvector",
        centrality_division_constant: float = 1.0,
        similarity_matrix: Optional[np.ndarray] = None,
        max_iter: int = 3000,
        patience: int = 300,
        metric: str = "sprime",
        verbose: bool = False,
        seed: Optional[int] = None,
    ):
        self.A = np.asarray(A, dtype=float)
        self.n = self.A.shape[0]
        self.pop_size = pop_size
        self.F = F
        self.CR = CR
        self.cg = centrality_weight
        self.max_iter = max_iter
        self.patience = patience
        self.metric = metric
        self.verbose = verbose
        self.rng = np.random.default_rng(seed)
        # Search a randomly relabelled copy; see `src.utils.objective.relabel`.
        self._q = self.rng.permutation(self.n)
        self.A = relabel(self.A, self._q)
        if similarity_matrix is not None:
            similarity_matrix = relabel(np.asarray(similarity_matrix), self._q)

        # As in `src/pso/pso.py`: a precomputed matrix overrides the parameters
        # that would build one, because under a searched blend the restart layer
        # chooses the guidance per run and `centrality_type` names the blend.
        if self.cg > 0.0:
            M = (
                np.asarray(similarity_matrix, dtype=float)
                if similarity_matrix is not None
                else centrality_similarity(
                    self.A, centrality_type, centrality_division_constant
                )
            )
            self.guidance = (M - M.min()) / (M.max() - M.min() + 1e-12)
        else:
            self.guidance = None

    def _score(self, X: np.ndarray) -> Tuple[np.ndarray, float]:
        P = hungarian_decode(X)
        return P, objective(self.A, P, metric=self.metric)

    def optimize(self) -> Tuple[np.ndarray, float, int]:
        n, k = self.n, self.pop_size
        if k < 4:
            raise ValueError("pop_size must be at least 4 for DE/rand/1")

        X = self.rng.random((k, n, n))
        scores = np.empty(k)
        best_P, best_score = None, float("inf")
        for i in range(k):
            P, s = self._score(X[i])
            scores[i] = s
            if s < best_score:
                best_P, best_score = P, s

        no_improve = 0
        for it in range(self.max_iter):
            improved = False
            for i in range(k):
                # Three distinct members, all different from the target.
                pool = [j for j in range(k) if j != i]
                r1, r2, r3 = self.rng.choice(pool, size=3, replace=False)

                mutant = X[r1] + self.F * (X[r2] - X[r3])
                if self.guidance is not None:
                    mutant = mutant + self.cg * (self.guidance - X[r1])
                np.clip(mutant, 0.0, 1.0, out=mutant)

                # Binomial crossover, with one coordinate forced to come from
                # the mutant so the trial is never a copy of the target.
                mask = self.rng.random((n, n)) < self.CR
                forced = (self.rng.integers(n), self.rng.integers(n))
                mask[forced] = True
                trial = np.where(mask, mutant, X[i])

                P, s = self._score(trial)
                if s <= scores[i]:
                    X[i], scores[i] = trial, s
                    if s < best_score:
                        best_P, best_score = P, s
                        improved = True

            no_improve = 0 if improved else no_improve + 1
            if self.verbose and it % 50 == 0:
                print(f"  gen {it}: best={best_score:.6f} (stall {no_improve})")
            if no_improve >= self.patience:
                break

        return unrelabel(best_P, self._q), best_score, int(np.trace(best_P))


def optimize_multiple_runs(
    A: np.ndarray,
    n_runs: int = 3,
    seed: Optional[int] = None,
    verbose: bool = False,
    **kwargs,
) -> Tuple[np.ndarray, float, int]:
    """Best of ``n_runs`` independent populations. Returns ``(P, score, F)``."""
    return multi_restart(
        lambda s, _i: DifferentialEvolution(A, seed=s, verbose=verbose, **kwargs),
        n_runs=n_runs,
        seed=seed,
        verbose=verbose,
    )
