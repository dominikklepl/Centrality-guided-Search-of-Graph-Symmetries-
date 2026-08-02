"""A single-restart entry point per method, shared by the budget-matched runs.

The ``run_*.py`` scripts each embed their own copy of "load the tuned
hyperparameters, loop over restarts, score, save". The budget-matched
experiment needs only the innermost part -- one restart, return a permutation --
under its own time budget, so that part is factored out here rather than
duplicated a fifth time.

Hyperparameters come from ``hyperparameters/{dir}{suffix}/best_params.pkl``.
``suffix`` defaults to ``_sprime`` (the V2 retuned values); pass ``""`` to use
the V1 pickles.
"""

import os
import pickle
from typing import Dict

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# method -> (hyperparameter directory stem, algorithm label used in solutions/)
METHODS = {
    "annealing": "sa_hyperopt",
    "annealing_centrality": "sa_centrality_hyperopt",
    "qsa": "qsa_hyperopt",
    "qsa_centrality": "qsa_centrality_hyperopt",
    "basin": "basin_hyperopt",
    "basin_centrality": "basin_centrality_hyperopt",
}


def load_params(method: str, suffix: str = "_sprime") -> Dict:
    """Tuned hyperparameters for one method."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {sorted(METHODS)}")
    path = os.path.join(PROJECT_ROOT, "hyperparameters",
                        METHODS[method] + suffix, "best_params.pkl")
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _basin_config(params: Dict) -> Dict:
    """Translate a BASIN parameter pickle into BASIN() keyword arguments.

    Mirrors run_basin.py: each penalty is only applied when its own
    ``constrain_*`` flag was selected by the search. Pickles written by the
    corrected ``scripts/hyperopt_basin.py`` carry no ``constrain_*`` flags at all,
    because every penalty weight is now searched unconditionally; the ``True``
    defaults below are what makes those pickles apply all of them.
    """
    m = (params.get("m_float", 10) if params.get("m_is_ratio", True)
         else int(params.get("m_int", 10)))
    return {
        "m": m,
        "gamma": params.get("gamma", 0.1) if params.get("constrain_dstoch", True) else 0.0,
        "learning_rate": params.get("learning_rate", 0.01),
        "fixed_point_penalty_weight": params.get("fixed_point_penalty_weight", 100.0),
        "beta": params.get("beta", 0.1),
        "lambda_l2": params.get("lambda_l2", 0.01) if params.get("constrain_l2", True) else 0.0,
        "lambda_ortho": params.get("lambda_ortho", 0.01) if params.get("constrain_ortho", True) else 0.0,
        "scheduler_factor": params.get("scheduler_factor", 0.1) if params.get("use_scheduler", True) else None,
        "scheduler_patience": params.get("scheduler_patience", 10) if params.get("use_scheduler", True) else 100,
        "init_method": params.get("init_method", "random"),
    }


def run_once(method: str, A: np.ndarray, seed: int, params: Dict,
             steps: int) -> np.ndarray:
    """One restart of `method` on `A`. Returns a permutation vector."""
    if method == "annealing":
        from src.annealing.sa import annealing
        np.random.seed(seed)
        perm, _ = annealing(A, steps=steps, temp=params["temp"])
        return np.asarray(perm, dtype=int)

    if method == "annealing_centrality":
        from src.annealing.sa_eigenvector_two_step import annealing
        np.random.seed(seed)
        perm, _ = annealing(
            A,
            steps=steps,
            temp=params["temp"],
            division_constant=params["division_constant"],
            probability_constant=params["probability_constant"],
            # run_annealing_centrality.py hardcodes "all" rather than reading
            # the tuned centrality_type; kept identical here on purpose.
            centrality_type="all",
        )
        return np.asarray(perm, dtype=int)

    if method == "qsa":
        from scipy.optimize import linear_sum_assignment
        from src.qsa.opt import QSA
        solver = QSA(max_iter=steps, tol=params.get("tol", 1e-8), rng=seed,
                     verbose=False)
        result = solver.solve(A=A, c=params.get("c", 10.0),
                              P0=params.get("P0", "barycenter"))
        _, col_ind = linear_sum_assignment(-result["P"])
        return np.asarray(col_ind, dtype=int)

    if method == "basin":
        from src.basin.opt import BASIN
        optimiser = BASIN(A=A, use_GPU=use_gpu(), max_iter=steps, seed=int(seed),
                          **_basin_config(params))
        P_hard, _, _ = optimiser.fit()
        return np.argmax(P_hard, axis=1).astype(int)

    raise ValueError(f"unknown method {method!r}")


def use_gpu() -> bool:
    """Whether BASIN should run on the GPU.

    run_basin.py passes ``use_GPU=True`` unconditionally, which is fine on a
    workstation with CUDA and fatal on umbriel (``pbsnodes`` reports ngpus 0/0).
    Ask torch instead, and let BASIN_USE_GPU=0 force it off.
    """
    if os.environ.get("BASIN_USE_GPU") == "0":
        return False
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False
