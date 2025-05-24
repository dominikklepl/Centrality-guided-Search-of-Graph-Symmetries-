#!/usr/bin/env python3
import os
import sys
import pickle
import mlflow
import numpy as np
import optuna
from optuna.integration.mlflow import MLflowCallback
import time
import traceback
from optuna.visualization import plot_optimization_history, plot_param_importances

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

# Import the PSO algorithm with centrality guidance
from src.pso.pso_centrality import optimize_multiple_runs  # noqa: E402

# Number of trials to run
N_TRIALS = 200
SEED = 42

def get_all_files(dir="data/training/", specific_type=None):
    """Get all pickle files from the training directory.

    Args:
        specific_type: Optional string to filter only specific graph types (BA, ER, LRM_ER_rewired)
    """
    training_dir = os.path.join(PROJECT_ROOT, dir)

    # Get all subdirectories
    subdirs = [
        d for d in os.listdir(training_dir) if os.path.isdir(os.path.join(training_dir, d))
    ]
    if specific_type:
        if specific_type in subdirs:
            subdirs = [specific_type]
        else:
            print(f"Warning: Graph type '{specific_type}' not found in training directory")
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
    """Run centrality-guided PSO with the given parameters on a single graph."""
    start_time = time.time()
    
    # Extract parameters for PSO
    n_particles = params.get("n_particles", 30)
    inertia_weight = params.get("inertia_weight", 0.7)
    cognitive_weight = params.get("cognitive_weight", 1.5)
    social_weight = params.get("social_weight", 1.5)
    centrality_weight = params.get("centrality_weight", 0.5)
    centrality_division_constant = params.get("centrality_division_constant", 1.0)
    centrality_type = params.get("centrality_type", "eigenvector")
    fixed_point_penalty = params.get("fixed_point_penalty", 10.0)
    
    # PSO parameters
    pso_params = {
        'n_particles': n_particles,
        'inertia_weight': inertia_weight,
        'cognitive_weight': cognitive_weight,
        'social_weight': social_weight,
        'centrality_weight': centrality_weight,
        'centrality_division_constant': centrality_division_constant,
        'centrality_type': centrality_type,
        'fixed_point_penalty': fixed_point_penalty,
        'max_iter': 30000,
        'verbose': False
    }
    
    # Run PSO
    P, S_value, fixed_points = optimize_multiple_runs(
        A=A,
        n_runs=3,
        seed=42,
        **pso_params
    )
    
    run_time = time.time() - start_time
    
    # Penalize solutions with too many fixed points
    if fixed_points > A.shape[0] / 2:
        return 1000, run_time
    else:
        return S_value, run_time


def objective(trial):
    """Objective function for hyperparameter optimization."""
    # Define the hyperparameters to optimize
    params = {
        "n_particles": trial.suggest_int("n_particles", 10, 100),
        "inertia_weight": trial.suggest_float("inertia_weight", 0.1, 0.9),
        "cognitive_weight": trial.suggest_float("cognitive_weight", 0.5, 2.5),
        "social_weight": trial.suggest_float("social_weight", 0.5, 2.5),
        "centrality_weight": trial.suggest_float("centrality_weight", 0.1, 2.0),
        "centrality_division_constant": trial.suggest_float("centrality_division_constant", 0.1, 5.0),
        "centrality_type": trial.suggest_categorical("centrality_type", ["eigenvector", "betweenness", "degree", "clustering"]),
        "fixed_point_penalty": trial.suggest_float("fixed_point_penalty", 1.0, 2000.0),
    }

    # Get all training files
    files = get_all_files(dir="data/training/")
    
    if not files:
        raise ValueError("No training files found. Make sure data/training/ directory exists and contains graph data.")

    # Track metrics for this trial
    energies = []
    run_times = []
    
    for f in files:
        try:
            with open(f, "rb") as file:
                data = pickle.load(file)
            
            for _, A in data.items():
                energy, run_time = run_one_graph(A, params)
                energies.append(energy)
                run_times.append(run_time)
                
                # Pruning: report intermediate value and check if trial should be pruned
                if len(energies) % 5 == 0:
                    intermediate_value = np.mean(energies)
                    trial.report(intermediate_value, len(energies))
                    if trial.should_prune():
                        raise optuna.TrialPruned()
                
        except Exception as e:
            print(f"Error processing file {f}: {e}")
            traceback.print_exc()
            continue

    # Return the average energy value across all graphs
    if not energies:
        return float('inf')  # Return infinity if no valid results
        
    mean_energy = np.mean(energies)
    mean_time = np.mean(run_times)
    
    # Log metrics for current trial
    mlflow.log_metric("mean_energy", mean_energy)
    mlflow.log_metric("mean_time", mean_time)
    
    # We want to minimize the energy value
    return mean_energy


# Main execution when script is run directly
if __name__ == "__main__":
    # Set up MLflow experiment
    experiment_name = "pso_centrality_optimization"
    mlflow.set_experiment(experiment_name)

    # Create MLflow callback for Optuna
    mlflow_callback = MLflowCallback(
        tracking_uri=mlflow.get_tracking_uri(),
        metric_name="mean_energy",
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
    output_dir = os.path.join(PROJECT_ROOT, "hyperparameters", "pso_centrality_hyperopt")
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
        mlflow.log_metric("best_mean_energy", best_trial.value)

        # Save best parameters as artifact
        mlflow.log_artifact(best_params_path)

        # Generate visualizations
        # Plot optimization history
        fig = plot_optimization_history(study)
        fig_path = os.path.join(output_dir, "optimization_history.png")
        fig.write_image(fig_path)
        mlflow.log_artifact(fig_path)

        # Plot parameter importances
        fig = plot_param_importances(study)
        fig_path = os.path.join(output_dir, "param_importances.png")
        fig.write_image(fig_path)
        mlflow.log_artifact(fig_path)

        print("Visualization plots saved.")
        
        # Create a simple README for the output directory
        readme_path = os.path.join(output_dir, "README.md")
        with open(readme_path, "w") as f:
            f.write("# Centrality-guided PSO Hyperparameter Optimization Results\n\n")
            f.write(f"Best trial value: {best_trial.value}\n\n")
            f.write("## Best Parameters:\n\n")
            for key, value in best_trial.params.items():
                f.write(f"- {key}: {value}\n")
            f.write("\n\nUse these parameters in the `optimize_multiple_runs()` function in `src/pso/pso_centrality.py`\n")
        
        mlflow.log_artifact(readme_path)
        
    print("Optimization complete!")
