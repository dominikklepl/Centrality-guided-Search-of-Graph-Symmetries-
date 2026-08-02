"""Centrality-guided quadratic symmetry approximation (SGQSA).

A thin wrapper over ``src.qsa.opt.QSA``. The guided variant is the same
Frank-Wolfe solver with one extra linear term in the relaxed objective, rewarding
assignments between nodes of similar centrality -- the same similarity matrix
``M[i, j] = 1 / (division_constant + |c_i - c_j|)`` that biases SGSA's swap
proposals, SGGA's mutations and SGPSO's velocities.

Sharing the solver rather than duplicating it is deliberate, for the reason given
in ``src/pso/pso_centrality.py``: a guided arm must differ from its unguided
counterpart *only* in the guidance, or the ablation measures the drift between
two files instead. Here there is one Frank-Wolfe loop, one convergence test, one
rounding, and ``centrality_weight`` is the single switch between the arms.

QSA is a relaxation, not a neighbourhood search, so guidance cannot act on move
proposals -- there are none. It can only deform the objective, which is what
``QSA.solve`` documents. Whether that helps is an empirical question this arm
exists to answer; a null result is reported as such.
"""

import sys
from pathlib import Path
from typing import Optional, Union

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.qsa.opt import QSA  # noqa: E402
from src.utils.objective import (  # noqa: E402
    GUIDANCE_BLENDS,
    centrality_similarity,
    guidance_matrices,
)

CENTRALITIES = ("eigenvector", "betweenness", "degree", "clustering")


class CentralityQSA(QSA):
    """``QSA`` with the centrality term on by default."""

    def __init__(
        self,
        centrality_weight: float = 1.0,
        centrality_type: str = "eigenvector",
        centrality_division_constant: float = 1.0,
        **kwargs,
    ):
        if centrality_weight <= 0.0:
            raise ValueError(
                "centrality_weight must be > 0 for the guided variant; "
                "use src.qsa.opt.QSA for the unguided one"
            )
        if centrality_type not in CENTRALITIES + GUIDANCE_BLENDS:
            raise ValueError(
                f"centrality_type must be one of {CENTRALITIES + GUIDANCE_BLENDS}, "
                f"got {centrality_type!r}"
            )
        super().__init__(**kwargs)
        self.centrality_weight = centrality_weight
        self.centrality_type = centrality_type
        self.centrality_division_constant = centrality_division_constant

    def solve(
        self,
        A: np.ndarray,
        c: Union[float, np.ndarray],
        P0="random_doubly_stochastic",
        M: Optional[np.ndarray] = None,
        centrality_weight: Optional[float] = None,
    ):
        """As ``QSA.solve``, with the similarity matrix built from ``A`` if absent.

        ``M`` is a function of the graph alone, so a caller that evaluates the
        same graph under several restarts can build it once and pass it in.
        """
        if M is None:
            if self.centrality_type in GUIDANCE_BLENDS:
                raise ValueError(
                    f"centrality_type={self.centrality_type!r} is a blend over the "
                    "restarts, so the matrix must come from `guidance_matrices` "
                    "and be passed as M; see `restart_matrices`"
                )
            M = centrality_similarity(
                A,
                centrality_type=self.centrality_type,
                division_constant=self.centrality_division_constant,
            )
        w = self.centrality_weight if centrality_weight is None else centrality_weight
        return super().solve(A=A, c=c, P0=P0, M=M, centrality_weight=w)


def restart_matrices(A, params, n_runs):
    """One guidance matrix per restart, from a tuned or sampled parameter dict.

    The QSA-side reading of the shared schedule: the two callers that drive
    restarts -- `scripts/hyperopt_qsa.py` and `run_qsa.py` -- take the blend, the
    weights and the division constant out of the same dict, so they cannot
    disagree about which restart is guided by what.
    """
    return guidance_matrices(
        A,
        params.get("centrality_type", "all"),
        n_runs,
        params.get("weights"),
        params.get("centrality_division_constant", 1.0),
    )
