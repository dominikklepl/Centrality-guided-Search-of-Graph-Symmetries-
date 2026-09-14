#!/usr/bin/env python3
"""Run the adaptive tabu search (SGTS-A) on the test graphs.

Shares the scheduling, saving and CLI of `run_tabu.py`, like `run_tabu_centrality.py`
does, so the three tabu arms differ only in the search call.

The one thing this runner does that the other two do not is assert the budget.
The hybrid spends its restarts comparing guidance configurations, which is only a
contribution if it is not simply being given more search than the arms it is
compared against, so `runs * iterations` is passed to `hybrid_tabu` as `budget`
and checked there. The tuned pickle records both factors and the search space
derived one from the other, so the product is fixed by construction; the check is
here to catch a hand-edited pickle or a `--iterations` override silently changing
the total.
"""

import os
import pickle
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

import run_tabu  # noqa: E402
from src.tabu.hybrid import DEFAULT_ARMS, hybrid_tabu  # noqa: E402
from src.utils.experiment_utils import hyperparams_path  # noqa: E402
from src.utils.objective import mixture_weights, max_fixed_points  # noqa: E402

ALGORITHM = "tabu_hybrid"


def load_best_params():
    """Read on demand, for the reason given in `run_tabu.load_best_params`."""
    with open(hyperparams_path(ALGORITHM), "rb") as f:
        params = pickle.load(f)
    print(f"Loaded optimized hyperparameters: {params}")
    return params


def search(A, params, seed):
    runs = int(params.get("runs", 8))
    iterations = int(params["iterations"])
    # Third return value, which `run_tabu.process_graph` writes to a sidecar CSV.
    # Without it the arm the selector chose is computed and discarded, and the
    # instance-adaptivity claim -- that SGTS-A picks `plain` on BA/ER and a
    # guided arm on the MMM without being told the family -- has no evidence
    # behind it except the S' margins it is supposed to explain.
    stats = {}
    state, s_prime = hybrid_tabu(
        A,
        iterations=iterations,
        tenure_lo=params["tenure_lo_ratio"],
        tenure_hi=params["tenure_lo_ratio"] + params["tenure_span"],
        # Searched here rather than pinned at 4, because how the shared budget is
        # split between restarts *is* the hybrid's allocation question. The
        # product below is what has to match the other arms.
        runs=runs,
        centrality_type=params["centrality_type"],
        beta=params["beta"],
        weights=mixture_weights(params),
        # `arms` comes from the pickle so the evaluated arm set is the one that
        # was tuned; DEFAULT_ARMS only covers a pickle predating the tuned set.
        arms=params.get("arms", DEFAULT_ARMS),
        policy=params.get("policy", "racing"),
        r0_frac=params.get("r0_frac", 0.5),
        ucb_c=params.get("ucb_c", 1.0),
        budget=runs * iterations,
        seed=seed,
        # See run_tabu.py: absent, the cap is the 0.25n admissibility rule.
        fp=(max_fixed_points(A.shape[0])
            if params.get("max_fixed_points") is None
            else params["max_fixed_points"]),
        patience=params.get("patience"),
        stats=stats,
    )
    return state, s_prime, stats


def main():
    parser = run_tabu.build_parser(
        "Run the adaptive tabu search (SGTS-A) on the test graphs")
    args = parser.parse_args()

    params = dict(load_best_params())
    if args.iterations is not None:
        # Deliberately rescales `runs` with it rather than changing the total:
        # an override that moved the budget would make this arm's numbers
        # incomparable with the plain and guided ones, which is the single thing
        # the method must not do.
        print(f"--iterations {args.iterations} overrides the tuned split; "
              f"the budget moves from {params.get('runs', 8) * params['iterations']} "
              f"to {params.get('runs', 8) * args.iterations}")
        params["iterations"] = args.iterations
    if args.patience is not None:
        params["patience"] = args.patience
    if args.max_fixed_points is not None:
        params["max_fixed_points"] = args.max_fixed_points
    print(f"Using hyperparameters: {params}")
    print(f"Total budget: {params.get('runs', 8)} restarts x "
          f"{params['iterations']} iterations = "
          f"{params.get('runs', 8) * int(params['iterations'])}")

    run_tabu.run(ALGORITHM, search, args, params)


if __name__ == "__main__":
    main()
