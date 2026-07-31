"""Centrality-guided particle swarm optimisation (SGPSO).

A thin wrapper over ``src.pso.pso``. The guided variant is the same swarm with a
fourth velocity term pulling each particle toward assignments between nodes of
similar centrality, exactly as SGSA biases its swap proposals and SGGA its
mutations.

Sharing the class rather than duplicating it is deliberate. compute-08 requires
that a guided variant differ from its unguided counterpart *only* in the
guidance: any divergence in swarm size, velocity clamp, decoding, stopping rule
or feasible set would confound the ablation. Two separately maintained files
drifted apart before -- the unguided runner ran 30000 iterations against the
guided one's 200, a 150x budget asymmetry favouring the unguided arm -- so here
there is one implementation and one default, and ``centrality_weight`` is the
single switch between the arms.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.pso.pso import ParticleSwarmOptimizer  # noqa: E402
from src.utils.objective import multi_restart  # noqa: E402


class CentralityParticleSwarmOptimizer(ParticleSwarmOptimizer):
    """``ParticleSwarmOptimizer`` with the centrality term on by default."""

    def __init__(self, A: np.ndarray, centrality_weight: float = 1.0, **kwargs):
        if centrality_weight <= 0.0:
            raise ValueError(
                "centrality_weight must be > 0 for the guided variant; "
                "use src.pso.pso.ParticleSwarmOptimizer for the unguided one"
            )
        super().__init__(A, centrality_weight=centrality_weight, **kwargs)


def optimize_multiple_runs(
    A: np.ndarray,
    n_runs: int = 3,
    seed: Optional[int] = None,
    verbose: bool = False,
    **kwargs,
) -> Tuple[np.ndarray, float, int]:
    """Best of ``n_runs`` independent guided swarms. Returns ``(P, score, F)``."""
    return multi_restart(
        lambda s: CentralityParticleSwarmOptimizer(A, seed=s, verbose=verbose, **kwargs),
        n_runs=n_runs,
        seed=seed,
        verbose=verbose,
    )
