"""Centrality-guided ant colony optimisation (SGACO).

A thin wrapper over ``src.aco.aco``. The guided colony is the same MAX-MIN Ant
System with the construction heuristic ``eta`` set to the centrality-similarity
matrix instead of the constant 1, so an ant prefers to map a node onto one of
comparable centrality -- the same bias SGSA applies to its swap proposals and
SGGA to its mutations.

Sharing the class is what makes the ablation interpretable. compute-08 requires
that a guided variant differ from its unguided counterpart *only* in the
guidance, and the previous pair failed that test twice over: the "unguided"
``aco.py`` had itself acquired the centrality-similarity heuristic, so both arms
were guided and the comparison measured nothing; and before that the unguided arm
used a degree-similarity heuristic, which is one of the four centralities SGSA
uses, so even the earlier pairing contrasted "centrality on top of degree"
against "degree" rather than guided against unguided. Setting ``eta = 1`` in the
unguided arm removes the heuristic entirely and leaves pheromone as its only
signal.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.aco.aco import AntColonyOptimizer  # noqa: E402
from src.utils.objective import multi_restart  # noqa: E402


class CentralityAntColonyOptimizer(AntColonyOptimizer):
    """``AntColonyOptimizer`` with the centrality heuristic on by default."""

    def __init__(self, A: np.ndarray, centrality_weight: float = 1.0, **kwargs):
        if centrality_weight <= 0.0:
            raise ValueError(
                "centrality_weight must be > 0 for the guided variant; "
                "use src.aco.aco.AntColonyOptimizer for the unguided one"
            )
        super().__init__(A, centrality_weight=centrality_weight, **kwargs)


def optimize_multiple_runs(
    A: np.ndarray,
    n_runs: int = 3,
    seed: Optional[int] = None,
    verbose: bool = False,
    **kwargs,
) -> Tuple[np.ndarray, float, int]:
    """Best of ``n_runs`` independent guided colonies. Returns ``(P, score, F)``."""
    return multi_restart(
        lambda s, _i: CentralityAntColonyOptimizer(A, seed=s, verbose=verbose, **kwargs),
        n_runs=n_runs,
        seed=seed,
        verbose=verbose,
    )
