#!/usr/bin/env python3
import os
import sys
import pickle
import numpy as np
import optuna
import time
# from optuna.visualization import plot_optimization_history, plot_param_importances

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the annealing algorithm and utilities
from src.annealing.sa import annealing  # noqa: E402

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
    """Run annealing with the given parameters on a single graph."""
    start_time = time.time()
    
    # Extract parameters
    temp = params.get("temp", 1.0)
    
    # Run annealing. runs=4 matches the guided variant's budget: SGSA is run with
    # centrality_type="all", which anneals once per centrality (eigenvector,
    # betweenness, degree, clustering) and keeps the best of the four. Without
    # runs=4 here the unguided baseline would get a quarter of the search budget
    # and no best-of-4 selection, so "SA vs SGSA" would not isolate the guidance.
    best_state, _ = annealing(
        a=A,
        b=None,
        temp=temp,
        steps=30000,
        runs=4,
    )
    
    # Score against the configured objective (S or S'); the >n/2 fixed-point
    # rejection of V1 is applied inside objective_score_from_perm.
    score = hc.objective_score_from_perm(A, best_state, metric=METRIC)
    run_time = time.time() - start_time

    return score, run_time


def objective(trial):
    """Objective function for hyperparameter optimization."""
    # Define the hyperparameters to optimize
    # Bounds default to 1e-5..1e-1 and are overridable with SYM_TEMP_MIN /
    # SYM_TEMP_MAX; see hyperopt_common.temp_range.
    t_lo, t_hi = hc.temp_range()
    params = {
        "temp": trial.suggest_float("temp", t_lo, t_hi, log=True),
    }

    # Get all training files
    files = get_all_files(dir=DATA_DIR)
    
    if not files:
        raise ValueError("No training files found. Make sure data/training/ directory exists and contains graph data.")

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
        return float('inf')  # Return infinity if no valid results
        
    mean_S_value = np.mean(res)
    mean_time = np.mean(run_times)
    

    return mean_S_value


# Main execution when script is run directly
if __name__ == "__main__":
    cfg = hc.parse_args("sa", default_trials=N_TRIALS, default_seed=SEED)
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
