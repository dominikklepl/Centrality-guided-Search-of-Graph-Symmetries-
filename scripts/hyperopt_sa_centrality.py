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
from src.annealing.sa_eigenvector_two_step import annealing  # noqa: E402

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
    division_constant = params.get("division_constant", 1.0)
    probability_constant = params.get("probability_constant", 1.0)
    centrality_type = params.get("centrality_type", "eigenvector")
    
    # Run annealing
    best_state, best_energy = annealing(
        a=A,
        b=None,
        temp=temp,
        steps=30000,
        division_constant=division_constant,
        probability_constant=probability_constant,
        centrality_type=centrality_type
    )
    
    # Score against the configured objective (S or S'); the >n/2 fixed-point
    # rejection of V1 is applied inside objective_score_from_perm.
    score = hc.objective_score_from_perm(A, best_state, metric=METRIC)
    run_time = time.time() - start_time

    return score, run_time


def objective(trial):
    """Objective function for hyperparameter optimization."""
    # Define the hyperparameters to optimize
    params = {
        # The acceptance criterion now works on dS' ~ 1e-3, not on the
        # integer-valued dD the submitted code annealed on, so the useful
        # temperature range is shifted by ~1e-3 and searched log-scaled. The
        # guidance ranges below are left exactly as in V1, so any change in the
        # tuned guidance strength is attributable to the corrected acceptance
        # rule rather than to a different search space.
        "temp": trial.suggest_float("temp", 1e-5, 1e-1, log=True),
        "division_constant": trial.suggest_float("division_constant", 0.001, 10.0, log=True),
        "probability_constant": trial.suggest_float("probability_constant", 0.001, 10.0, log=True),
        "centrality_type": "all" #trial.suggest_categorical("centrality_type", ["eigenvector", "betweenness", "degree", "clustering"]),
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
    cfg = hc.parse_args("sa_centrality", default_trials=N_TRIALS, default_seed=SEED)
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
