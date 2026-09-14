#!/usr/bin/env python3
"""Run centrality-guided tabu search (SGTS) on the test graphs.

Shares the scheduling, saving and CLI of `run_tabu.py`; only the search call and
the algorithm name differ, so the two arms cannot drift apart in anything but
the guidance.
"""

import os
import pickle
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

import run_tabu  # noqa: E402
from src.tabu.tabu_centrality import guided_tabu  # noqa: E402
from src.utils.experiment_utils import hyperparams_path  # noqa: E402
from src.utils.objective import mixture_weights, max_fixed_points  # noqa: E402

ALGORITHM = "tabu_centrality"


def load_best_params():
    """Read on demand, for the reason given in `run_tabu.load_best_params`."""
    with open(hyperparams_path(ALGORITHM), "rb") as f:
        params = pickle.load(f)
    print(f"Loaded optimized hyperparameters: {params}")
    return params


def search(A, params, seed):
    return guided_tabu(
        A,
        iterations=int(params["iterations"]),
        tenure_lo=params["tenure_lo_ratio"],
        tenure_hi=params["tenure_lo_ratio"] + params["tenure_span"],
        # Fixed at 4, not tuned: matches SA's hard-coded runs=4 so the per-run
        # budget is comparable. Distinct from --restarts, the 5 recorded runs.
        runs=4,
        centrality_type=params["centrality_type"],
        beta=params["beta"],
        candidate_fraction=params["candidate_fraction"],
        # Both channels, read from the pickle. Omitting them makes `guided_tabu`
        # fall back to its `guidance_mode="mask", bias_strength=0.0` defaults,
        # i.e. a configuration the search did not select: the adopted pickle says
        # `both` with bias 0.0109. The effect on the reported numbers is small
        # only because the tuned bias is nearly zero -- the tuned
        # `candidate_fraction` of 0.96 was applied either way -- but nothing
        # guaranteed that, and a retune with a live bias would have been silently
        # discarded.
        guidance_mode=params.get("guidance_mode", "mask"),
        bias_strength=params.get("bias_strength", 0.0),
        weights=mixture_weights(params),
        seed=seed,
        # See run_tabu.py: absent, the cap is the 0.25n admissibility rule.
        fp=(max_fixed_points(A.shape[0])
            if params.get("max_fixed_points") is None
            else params["max_fixed_points"]),
        patience=params.get("patience"),
    )


def main():
    parser = run_tabu.build_parser(
        "Run centrality-guided tabu search (SGTS) on the test graphs")
    args = parser.parse_args()

    params = dict(load_best_params())
    if args.iterations is not None:
        params["iterations"] = args.iterations
    if args.patience is not None:
        params["patience"] = args.patience
    if args.max_fixed_points is not None:
        params["max_fixed_points"] = args.max_fixed_points
    print(f"Using hyperparameters: {params}")

    run_tabu.run(ALGORITHM, search, args, params)


if __name__ == "__main__":
    main()
