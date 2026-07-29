#!/usr/bin/env python3
import os
import sys
import pickle
import numpy as np
import optuna
import time
# from optuna.visualization import plot_optimization_history, plot_param_importances
from scipy.optimize import linear_sum_assignment

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the QSA algorithm
from src.qsa.opt import QSA  # noqa: E402

import hyperopt_common as hc  # noqa: E402

# Set from the CLI in __main__; module level so objective() can read them.
# Defaults reproduce the V1 behaviour (tune against the raw score S).
METRIC = "s"
DATA_DIR = "data/training/"

# get_all_files lives in hyperopt_common so all four searches enumerate the
# training graphs in the same deterministic order.
get_all_files = hc.get_all_files


# Number of trials to run
N_TRIALS = 500
SEED = 42


def run_one_graph(A, params):
    """Run QSA with the given parameters on a single graph."""
    start_time = time.time()

    # Extract parameters
    c = params.get("c", 10.0)
    init_method = params.get("init_method", "random_doubly_stochastic")
    max_iter = params.get("max_iter", 30000)

    # Run QSA
    qsa = QSA(max_iter=max_iter, tol=1e-8, rng=SEED, verbose=0)

    result = qsa.solve(A=A, c=c, P0=init_method)

    # Extract the doubly stochastic matrix P
    P_ds = result["P"]
    n = A.shape[0]

    # Convert to a permutation matrix using the Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(-P_ds)  # Negative for maximization

    # Create permutation matrix
    P = np.zeros((n, n))
    P[row_ind, col_ind] = 1

    # Score against the configured objective (S or S'); the >n/2 fixed-point
    # rejection of V1 is applied inside objective_score.
    score = hc.objective_score(A, P, metric=METRIC)
    run_time = time.time() - start_time

    return score, run_time


def objective(trial):
    """Objective function for hyperparameter optimization."""
    # Define the hyperparameters to optimize
    params = {
        "c": trial.suggest_float("c", 1.0, 30.0),
        "init_method": trial.suggest_categorical(
            "init_method",
            ["barycenter", "random_permutation", "random_doubly_stochastic"],
        ),
    }

    # Get all training files
    files = get_all_files(dir=DATA_DIR)

    if not files:
        raise ValueError(
            "No training files found. Make sure data/training/ directory exists and contains graph data."
        )

    # Track metrics for this trial
    res = []
    run_times = []

    for f in files:
        with open(f, "rb") as file:
            data = pickle.load(file)

        for _, A in data.items():
            S_value, run_time = run_one_graph(A, params)
            res.append(S_value)
            run_times.append(run_time)

            # Pruning: report intermediate value and check if trial should be pruned
            if len(res) % 5 == 0:
                intermediate_value = np.mean(res)
                trial.report(intermediate_value, len(res))
                if trial.should_prune():
                    raise optuna.TrialPruned()

    # Return the average energy value across all graphs
    if not res:
        return float("inf")  # Return infinity if no valid results

    mean_S_value = np.mean(res)
    mean_time = np.mean(run_times)


    return mean_S_value


# Main execution when script is run directly
if __name__ == "__main__":
    cfg = hc.parse_args("qsa", default_trials=N_TRIALS, default_seed=SEED)
    METRIC = cfg.metric
    DATA_DIR = cfg.data_dir
    SEED = cfg.seed

    print(f"==== {cfg.method} hyperparameter search ====")
    print(f"  objective : {cfg.metric}")
    print(f"  trials    : {cfg.trials}")
    print(f"  storage   : {cfg.storage or 'in-memory'}")
    print(f"  output    : {cfg.output_dir}")

    study = hc.build_study(cfg)

    study.optimize(
        objective,
        n_trials=cfg.trials,
        n_jobs=cfg.n_jobs,
        show_progress_bar=cfg.n_jobs == 1,
    )

    hc.save_best(cfg, study, notes="Run with `--metric sprime` to tune against the fixed-point-normalised score.")
    print("Optimization complete!")
