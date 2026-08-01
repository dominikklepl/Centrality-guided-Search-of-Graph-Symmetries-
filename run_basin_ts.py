#!/usr/bin/env python3
"""Run BASIN-TS (the memetic arm) on the test graphs.

Shares the scheduling, saving and CLI of `run_tabu.py`, which already carries
the timing-file naming that `scripts/collect_results.py` expects; only the
search call and the algorithm name differ.
"""

import os
import pickle
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

import run_tabu  # noqa: E402
from src.basin.memetic import basin_ts  # noqa: E402
from src.utils.experiment_utils import hyperparams_path  # noqa: E402

ALGORITHM = "basin_ts"


def _fallback_params():
    """The untuned composition, used until the search has written a pickle.

    Exactly the first point `scripts/hyperopt_basin_ts.py` enqueues: the two
    adopted component configurations, composed. Keeping the fallback identical
    to warm-start trial 0 means a run made before tuning finishes is a run of a
    configuration the search will also have measured, rather than of an
    arbitrary third thing.
    """
    with open(hyperparams_path("basin"), "rb") as fh:
        basin = pickle.load(fh)
    with open(hyperparams_path("tabu"), "rb") as fh:
        tabu = pickle.load(fh)
    params = dict(basin)
    params.update(
        {
            "max_iter": 2000,
            "rounding": "wide",
            "refine_iterations": int(tabu["iterations"]),
            "tenure_lo_ratio": tabu["tenure_lo_ratio"],
            "tenure_span": tabu["tenure_span"],
        }
    )
    return params


try:
    with open(hyperparams_path(ALGORITHM), "rb") as f:
        BEST_PARAMS = pickle.load(f)
    print(f"Loaded optimized hyperparameters: {BEST_PARAMS}")
except (FileNotFoundError, EOFError):
    BEST_PARAMS = _fallback_params()
    print(f"No tuned {ALGORITHM} parameters found; using the untuned composition "
          f"of the adopted BASIN and tabu configurations: {BEST_PARAMS}")


def search(A, params, seed):
    perm, _, s_prime = basin_ts(A, params, seed=seed)
    return perm, s_prime


def main():
    parser = run_tabu.build_parser("Run BASIN-TS (memetic arm) on the test graphs")
    args = parser.parse_args()

    params = dict(BEST_PARAMS)
    # --iterations is run_tabu's name for the search budget; here it is the
    # refinement budget, which is the only one worth overriding from the CLI.
    if args.iterations is not None:
        params["refine_iterations"] = args.iterations
    if args.max_fixed_points is not None:
        params["max_fixed_points"] = args.max_fixed_points
    print(f"Using hyperparameters: {params}")

    run_tabu.run(ALGORITHM, search, args, params)


if __name__ == "__main__":
    main()
