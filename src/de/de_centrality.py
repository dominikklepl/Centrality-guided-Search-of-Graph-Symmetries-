"""Centrality-guided differential evolution (SGDE).

A thin wrapper over ``src.de.de``. The guided variant adds a pull toward
assignments between nodes of similar centrality to the DE mutant, in the same
form PSO adds it to the velocity, so "guided" means the same thing across both
population methods.

As with the PSO and ACO pairs, the class is shared rather than duplicated so the
guided and unguided arms provably differ only in the guidance, as compute-08
requires.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.de.de import DifferentialEvolution  # noqa: E402
from src.utils.objective import multi_restart  # noqa: E402


class CentralityDifferentialEvolution(DifferentialEvolution):
    """``DifferentialEvolution`` with the centrality term on by default."""

    def __init__(self, A: np.ndarray, centrality_weight: float = 1.0, **kwargs):
        if centrality_weight <= 0.0:
            raise ValueError(
                "centrality_weight must be > 0 for the guided variant; "
                "use src.de.de.DifferentialEvolution for the unguided one"
            )
        super().__init__(A, centrality_weight=centrality_weight, **kwargs)


def optimize_multiple_runs(
    A: np.ndarray,
    n_runs: int = 3,
    seed: Optional[int] = None,
    verbose: bool = False,
    **kwargs,
) -> Tuple[np.ndarray, float, int]:
    """Best of ``n_runs`` independent guided populations. Returns ``(P, score, F)``."""
    return multi_restart(
        lambda s: CentralityDifferentialEvolution(A, seed=s, verbose=verbose, **kwargs),
        n_runs=n_runs,
        seed=seed,
        verbose=verbose,
    )
