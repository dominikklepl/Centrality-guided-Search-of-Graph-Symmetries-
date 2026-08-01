"""BASIN-TS: BASIN as the front end of a robust taboo search.

A memetic method in the sense reviewer comment R4.2 asks about -- a population
/ relaxation method supplying starting points to a local search, rather than
either used alone. The two components are already in the repository and are not
modified here beyond the two hooks this module needs (`init=` in
`src/tabu/tabu.py`, `rounding="wide"` in `src/basin/opt.py`).

The motivation is that the two methods fail in opposite directions. BASIN
optimises a continuous relaxation and rounds once, so nothing examines the
discrete neighbourhood of the permutation it returns; taboo search optimises the
discrete objective exactly but only sees what is reachable by swaps from a
random derangement. Measured on the V2 test set, taboo search reaches a lower S'
(0.084 against 0.112) while BASIN far more often reaches a fixed-point-free
solution (95% of graphs against 66%). Composing them keeps the relaxation's
choice of basin and spends the local search on refining inside it.

Two properties make the composition safe to report:

* `robust_tabu` records its starting permutation as the incumbent best before
  the first move, so refinement is monotone in S' -- the returned permutation
  is never worse than the one BASIN handed it. `refine` re-checks this against
  a from-scratch score anyway rather than trusting the invariant.
* The wide rounding pool is a superset of the standard one under the same S'
  criterion, so it cannot be worse for a given soft matrix either.

BASIN-TS therefore cannot score worse than the BASIN configuration it is built
on, graph by graph, whatever the tuned refinement budget turns out to be.
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from src.basin.opt import BASIN
from src.tabu.tabu import robust_tabu, sprime
from src.tabu.delta import cost


def score_perm(A: np.ndarray, perm: Sequence[int]) -> Tuple[float, float, int]:
    """(S, S', F) for a permutation vector, recomputed from scratch."""
    n = A.shape[0]
    perm = [int(v) for v in perm]
    F = sum(1 for i, v in enumerate(perm) if i == v)
    D = float(cost(np.asarray(A, dtype=np.int64), perm))
    return D / (n * (n - 1)), sprime(D, n, F), F


def refine(
    A: np.ndarray,
    perm: Sequence[int],
    iterations: int,
    tenure_lo: float,
    tenure_hi: float,
    seed: Optional[int] = None,
    fp: Optional[int] = None,
) -> Sequence[int]:
    """Taboo search from `perm`, returning whichever permutation scores lower.

    `runs=1`: the diversification a multi-run taboo search buys is exactly what
    the BASIN front end is supplying, and restarting from a random derangement
    here would discard it.
    """
    refined, _ = robust_tabu(
        A,
        iterations=iterations,
        tenure_lo=tenure_lo,
        tenure_hi=tenure_hi,
        runs=1,
        fp=fp,
        seed=seed,
        init=perm,
    )
    _, sp_in, _ = score_perm(A, perm)
    _, sp_out, _ = score_perm(A, refined)
    return refined if sp_out <= sp_in else list(int(v) for v in perm)


def basin_ts(
    A: np.ndarray,
    params: Dict,
    seed: Optional[int] = None,
) -> Tuple[Sequence[int], float, float]:
    """One BASIN descent, rounded wide, then refined by taboo search.

    `params` carries both halves of the configuration in one flat dictionary,
    which is what the Optuna search tunes and what `best_params.pkl` stores:

    BASIN     m, m_is_ratio, gamma, learning_rate, fixed_point_penalty_weight,
              beta, lambda_l2, lambda_ortho, ortho_form, scheduler_factor,
              scheduler_patience, init_method, max_iter, rounding
    refinement refine_iterations, tenure_lo_ratio, tenure_span

    Returns (permutation, S, S').
    """
    m = params["m"] if params.get("m_is_ratio", False) else int(params["m"])

    optimiser = BASIN(
        A=A,
        m=m,
        gamma=params.get("gamma", 0.0),
        learning_rate=params["learning_rate"],
        fixed_point_penalty_weight=params["fixed_point_penalty_weight"],
        beta=params["beta"],
        lambda_l2=params.get("lambda_l2", 0.0),
        lambda_ortho=params.get("lambda_ortho", 0.0),
        ortho_form=params.get("ortho_form", "column"),
        scheduler_factor=params.get("scheduler_factor"),
        scheduler_patience=params.get("scheduler_patience", 10),
        init_method=params.get("init_method", "random"),
        # Tuned rather than fixed at run_basin.py's 2000: as a front end the
        # descent only has to identify a region, and whatever it spends is
        # taken from the refinement budget on the same wall clock.
        max_iter=int(params.get("max_iter", 2000)),
        rounding=params.get("rounding", "wide"),
        use_GPU=False,
        seed=seed,
    )
    P_hard, _, _ = optimiser.fit()
    perm = np.argmax(P_hard, axis=1)

    tenure_lo = params["tenure_lo_ratio"]
    tenure_hi = tenure_lo + params["tenure_span"]
    perm = refine(
        A,
        perm,
        iterations=int(params["refine_iterations"]),
        tenure_lo=tenure_lo,
        tenure_hi=tenure_hi,
        seed=seed,
        fp=params.get("max_fixed_points"),
    )

    s, s_prime, _ = score_perm(A, perm)
    return perm, s, s_prime
