"""Particle swarm optimisation for approximate graph symmetry.

Each particle carries a real-valued n x n matrix -- a relaxation of the
permutation, in the same spirit as QSA's doubly stochastic matrix and BASIN's
low-rank factorisation -- and commits to a permutation by solving the assignment
problem on it. Velocity updates are the textbook inertia/cognitive/social form;
the guided variant adds a fourth pull toward pairs of nodes with similar
centrality (see ``pso_centrality``).

This is a rewrite. The first implementation was measurably non-functional -- on a
20-node BA graph it returned exactly the score of a random permutation in 0.01 s
-- for three separate reasons, each fixed here:

1. ``no_improve_count`` was incremented once per *particle* rather than once per
   iteration, so a 30-particle swarm exhausted ``patience=20`` after a single
   sweep. Every reported run was one iteration long.
2. Positions were pushed through a row-wise softmax after every update. The
   entries sit around 1/n with differences of the same order, and ``exp`` of that
   is nearly uniform, so the decode was reading argmax off numerical noise.
3. Decoding was greedy global argmax. That is a heuristic for exactly the
   assignment problem ``scipy.optimize.linear_sum_assignment`` solves optimally,
   so it discarded solution quality for no saving.

Scoring is the fixed-point-normalised S' on the feasible set ``F <= n-2``, taken
from ``src.utils.objective`` so that PSO, DE and the tuning harness all
optimise one definition. The tighter ``F > 0.25n`` cutoff is a tuning device and
lives in ``scripts/hyperopt_common``, not here.

The n x n encoding was chosen over the cheaper random-key alternative (a vector
in R^n decoded by ``argsort``) after measuring both. At a matched iteration
budget they reach the same quality, and random keys get there roughly four times
faster; but centrality guidance has no principled expression under an argsort
decode, because the rank a node receives is unrelated to the centrality of the
node it is matched with. Since the guided and unguided variants must differ only
in the guidance, the encoding that can carry guidance sets the choice for both.
The n x n form also matches how QSA and BASIN relax the problem.

Two standard remedies for the swarm collapse visible here (diversity falls from
0.25 to 0.02 over 600 iterations) were tested and rejected on measurement: a ring
topology and stagnation-triggered re-initialisation both made the mean score
worse. Convergence is instead controlled by the annealed inertia weight.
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


class ParticleSwarmOptimizer:
    """Swarm over relaxed permutation matrices, decoded by the Hungarian algorithm.

    Parameters
    ----------
    A : adjacency matrix.
    n_particles : swarm size.
    inertia_weight, inertia_weight_final : the inertia coefficient is annealed
        linearly from the first to the second across the iteration budget --
        wide exploration early, refinement late. Setting them equal recovers a
        constant inertia.
    cognitive_weight, social_weight : pull toward the particle's own best and
        the swarm best.
    centrality_weight : pull toward centrality-similar assignments. ``0.0``
        disables the term, and the centrality matrix is then never computed, so
        the unguided variant pays nothing for the option's existence. This is
        the *only* difference between this class and the guided variant.
    centrality_type, centrality_division_constant : define the similarity matrix
        (ignored when ``centrality_weight == 0``).
    v_max : velocity clamp, in units of the [0, 1] position range.
    max_iter : iteration budget.
    patience : iterations without an improvement in the swarm best before
        stopping. Counted per iteration, which is what "patience" means.
    metric : ``'sprime'`` (the reported objective) or ``'s'``.
    """

    def __init__(
        self,
        A: np.ndarray,
        n_particles: int = 30,
        inertia_weight: float = 0.9,
        inertia_weight_final: float = 0.4,
        cognitive_weight: float = 1.5,
        social_weight: float = 1.5,
        centrality_weight: float = 0.0,
        centrality_type: str = "eigenvector",
        centrality_division_constant: float = 1.0,
        similarity_matrix: Optional[np.ndarray] = None,
        v_max: float = 0.2,
        max_iter: int = 3000,
        patience: int = 300,
        metric: str = "sprime",
        verbose: bool = False,
        seed: Optional[int] = None,
    ):
        self.A = np.asarray(A, dtype=float)
        self.n = self.A.shape[0]
        self.n_particles = n_particles
        self.w_start = inertia_weight
        self.w_end = inertia_weight_final
        self.c1 = cognitive_weight
        self.c2 = social_weight
        self.cg = centrality_weight
        self.v_max = v_max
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

        # Guidance target, rescaled to the [0, 1] range the positions live in so
        # that its pull is commensurate with the cognitive and social terms.
        # A precomputed matrix wins over the pair of parameters that would build
        # one: under a searched blend the restart layer decides which guidance
        # this run gets, and `centrality_type` then names a blend rather than a
        # measure. The rescale is applied either way, so a blended matrix reaches
        # the velocity update on exactly the scale a single-measure one does.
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
        n, k = self.n, self.n_particles

        X = self.rng.random((k, n, n))
        V = self.rng.uniform(-self.v_max, self.v_max, size=(k, n, n))

        pbest_X = X.copy()
        pbest_score = np.empty(k)
        gbest_P, gbest_score, gbest_X = None, float("inf"), X[0].copy()
        for i in range(k):
            P, s = self._score(X[i])
            pbest_score[i] = s
            if s < gbest_score:
                gbest_P, gbest_score, gbest_X = P, s, X[i].copy()

        no_improve = 0
        for it in range(self.max_iter):
            w = self.w_start + (self.w_end - self.w_start) * it / max(
                1, self.max_iter - 1
            )

            r1 = self.rng.random((k, n, n))
            r2 = self.rng.random((k, n, n))
            V = (
                w * V
                + self.c1 * r1 * (pbest_X - X)
                + self.c2 * r2 * (gbest_X[None, :, :] - X)
            )
            if self.guidance is not None:
                r3 = self.rng.random((k, n, n))
                V += self.cg * r3 * (self.guidance[None, :, :] - X)

            np.clip(V, -self.v_max, self.v_max, out=V)
            X = np.clip(X + V, 0.0, 1.0)

            improved = False
            for i in range(k):
                P, s = self._score(X[i])
                if s < pbest_score[i]:
                    pbest_score[i] = s
                    pbest_X[i] = X[i]
                if s < gbest_score:
                    gbest_P, gbest_score, gbest_X = P, s, X[i].copy()
                    improved = True

            # Once per iteration, not once per particle.
            no_improve = 0 if improved else no_improve + 1
            if self.verbose and it % 50 == 0:
                print(f"  iter {it}: best={gbest_score:.6f} (stall {no_improve})")
            if no_improve >= self.patience:
                break

        return unrelabel(gbest_P, self._q), gbest_score, int(np.trace(gbest_P))


def optimize_multiple_runs(
    A: np.ndarray,
    n_runs: int = 3,
    seed: Optional[int] = None,
    verbose: bool = False,
    **kwargs,
) -> Tuple[np.ndarray, float, int]:
    """Best of ``n_runs`` independent swarms. Returns ``(P, score, fixed_points)``."""
    return multi_restart(
        lambda s, _i: ParticleSwarmOptimizer(A, seed=s, verbose=verbose, **kwargs),
        n_runs=n_runs,
        seed=seed,
        verbose=verbose,
    )
