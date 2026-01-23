#!/usr/bin/env python3
import os
import sys
import pickle
import mlflow
import numpy as np
import optuna
from optuna.integration.mlflow import MLflowCallback
import time
# from optuna.visualization import plot_optimization_history, plot_param_importances
from scipy.optimize import linear_sum_assignment

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

# Import the QSA algorithm
from src.qsa.opt import QSA  # noqa: E402

# Number of trials to run
N_TRIALS = 500
SEED = 42


def get_all_files(dir="data/training/", specific_type=None):
    """Get all pickle files from the training directory.

    Args:
        specific_type: Optional string to filter only specific graph types (BA, ER, LRM_ER_rewired)
    """
    training_dir = os.path.join(PROJECT_ROOT, dir)

    # Get all subdirectories
    subdirs = [
        d
        for d in os.listdir(training_dir)
        if os.path.isdir(os.path.join(training_dir, d))
    ]
    if specific_type:
        if specific_type in subdirs:
            subdirs = [specific_type]
        else:
            print(
                f"Warning: Graph type '{specific_type}' not found in training directory"
            )
            return {}

    all_files = []
    for subdir in subdirs:
        subdir_path = os.path.join(training_dir, subdir)

        # Get all pickle files that don't end with _allInfo.p
        pickles = [
            f
            for f in os.listdir(subdir_path)
            if f.endswith(".p") and not f.endswith("_allInfo.p")
        ]

        for pickle_file in pickles:
            all_files.append(os.path.join(subdir_path, pickle_file))

    return all_files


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

    # Convert permutation matrix to permutation vector
    perm = np.argmax(P, axis=1)

    # Calculate number of fixed points in the solution
    fixed_points = sum(i == p for i, p in enumerate(perm))

    # Recompute S_value (Frobenius norm)
    PAP = P @ A @ P.T
    S_value = np.linalg.norm(A - PAP, "fro") ** 2 / (n * (n - 1))

    run_time = time.time() - start_time

    # Penalize solutions with too many fixed points
    if fixed_points > P.shape[0] / 2:
        return 1000, run_time
    else:
        return S_value, run_time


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
    files = get_all_files(dir="data/training/")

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

    # Log metrics for current trial
    mlflow.log_metric("mean_s_value", mean_S_value)
    mlflow.log_metric("mean_time", mean_time)

    return mean_S_value


# Main execution when script is run directly
if __name__ == "__main__":
    # Set up MLflow experiment
    experiment_name = "qsa_optimization"
    mlflow.set_experiment(experiment_name)

    # Create MLflow callback for Optuna
    mlflow_callback = MLflowCallback(
        tracking_uri=mlflow.get_tracking_uri(),
        metric_name="mean_s_value",
        create_experiment=False,
        mlflow_kwargs={"nested": True},
    )

    # Create a study object and optimize the objective function
    pruner = optuna.pruners.HyperbandPruner()
    study = optuna.create_study(
        study_name=experiment_name,
        direction="minimize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=pruner,
    )

    # Run the optimization with MLflow callback and progress bar
    print(f"Starting optimization with {N_TRIALS} trials...")
    study.optimize(
        objective,
        n_trials=N_TRIALS,
        callbacks=[mlflow_callback],
        show_progress_bar=True,
    )

    # Print the best parameters
    print("Best trial:")
    best_trial = study.best_trial
    print(f"  Value: {best_trial.value}")
    print("  Params: ")
    for key, value in best_trial.params.items():
        print(f"    {key}: {value}")

    # Create output directory if it doesn't exist
    output_dir = os.path.join(PROJECT_ROOT, "hyperparameters", "qsa_hyperopt")
    os.makedirs(output_dir, exist_ok=True)

    # Save the best parameters to a file in the output directory
    best_params = study.best_params
    best_params_path = os.path.join(output_dir, "best_params.pkl")
    with open(best_params_path, "wb") as f:
        pickle.dump(best_params, f)
    print(f"Best parameters saved to '{best_params_path}'")
    mlflow.end_run()

    # Start a new MLflow run to log the best model
    with mlflow.start_run(run_name="best_model"):
        # Log best parameters
        for key, value in best_params.items():
            mlflow.log_param(key, value)

        # Log best value as metric
        mlflow.log_metric("mean_s_value", best_trial.value)

        # Save best parameters as artifact
        mlflow.log_artifact(best_params_path)

        # Create a simple README for the output directory
        readme_path = os.path.join(output_dir, "README.md")
        with open(readme_path, "w") as f:
            f.write("# QSA Hyperparameter Optimization Results\n\n")
            f.write(f"Best trial value: {best_trial.value}\n\n")
            f.write("## Best Parameters:\n\n")
            for key, value in best_trial.params.items():
                f.write(f"- {key}: {value}\n")
            f.write(
                "\n\nUse these parameters in the `QSA` class in `src/qsa/opt.py`:\n"
            )
            f.write("- `c`: The fixed point penalty parameter\n")
            f.write(
                "- `init_method`: The initialization method for the doubly stochastic matrix\n"
            )
            f.write("- `max_iter`: Maximum number of Frank-Wolfe iterations\n")

        mlflow.log_artifact(readme_path)

    print("Optimization complete!")
