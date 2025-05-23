import os
import sys

import pickle

import mlflow
import numpy as np
import optuna
from optuna.integration.mlflow import MLflowCallback
from tqdm import tqdm

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
from src.kissing.opt import SymmetryOptSoftmax, multi_restart_symmetry_opt  # noqa: E402


def get_all_files(dir="data/training/", specific_type=None):
    """Get all pickle files from the test directory.

    Args:
        specific_type: Optional string to filter only specific graph types (BA, ER, LRM_ER_rewired)
    """
    test_dir = os.path.join(PROJECT_ROOT, dir)

    # Get all subdirectories
    subdirs = [
        d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))
    ]
    if specific_type:
        if specific_type in subdirs:
            subdirs = [specific_type]
        else:
            print(f"Warning: Graph type '{specific_type}' not found in test directory")
            return {}

    all_files = []
    for subdir in subdirs:
        subdir_path = os.path.join(test_dir, subdir)

        # Get all pickle files that don't end with _allInfo.p
        pickles = [
            f
            for f in os.listdir(subdir_path)
            if f.endswith(".p") and not f.endswith("_allInfo.p")
        ]

        for pickle_file in pickles:
            all_files.append(os.path.join(subdir_path, pickle_file))

    return all_files


def kiss_one_graph(A, optimiser):
    optimiser.reset(A)
    P, S_value, all_runs = multi_restart_symmetry_opt(
        optimizer=optimiser, num_restarts=5,
    )
    
    fixed_points = np.sum(np.diag(P))
    
    if fixed_points > P.shape[0]/2:
        return 1000
    else:
        return S_value + fixed_points


def objective(trial):
    params = {
        "m_is_ratio": trial.suggest_categorical("m_is_ratio", [True, False]),
        "gamma": trial.suggest_float("gamma", 0.001, 1.0, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "fixed_point_penalty_weight": trial.suggest_float(
            "fixed_point_penalty_weight", 100.0, 1000.0
        ),
        "beta": trial.suggest_float("beta", 1.0, 200.0),
        "use_scheduler": trial.suggest_categorical("use_scheduler", [True, False]),
    }
    
    if params["m_is_ratio"]:
        params["m"] = trial.suggest_float("m_float", 0.01, 2.0)
    else:
        params["m"] = trial.suggest_int("m_int", 1, 500)

    if params["use_scheduler"]:
        params["scheduler_factor"] = trial.suggest_float("scheduler_factor", 0.5, 0.999)
        params["scheduler_patience"] = trial.suggest_int("scheduler_patience", 1, 100)
    else:
        params["scheduler_patience"] = None
        params["scheduler_factor"] = None

    optimiser = SymmetryOptSoftmax(
        A=np.zeros((10, 10)), # a dummy graph to initialize the optimiser
        m=params["m"],
        gamma=params["gamma"],
        learning_rate=params["learning_rate"],
        fixed_point_penalty_weight=params["fixed_point_penalty_weight"],
        beta=params["beta"],
        scheduler_factor=params["scheduler_factor"],
        scheduler_patience=params["scheduler_patience"],
    )

    files = get_all_files(dir="data/training/")

    res = []
    # Add progress bar for processing graphs
    with tqdm(total=len(files), desc="Processing graphs", leave=False) as pbar_graphs:
        for f in files:
            with open(f, "rb") as file:
                data = pickle.load(file)
            with tqdm(
                total=len(data), desc=f"Graphs in {os.path.basename(f)}", leave=False
            ) as pbar_instances:
                for _, A in data.items():
                    S_value = kiss_one_graph(A, optimiser)
                    res.append(S_value)
                    pbar_instances.update(1)
                    # Pruning: report intermediate value and check if trial should be pruned
                    if len(res) % 6 == 0:
                        intermediate_value = np.mean(res)
                        trial.report(intermediate_value, len(res))
                        if trial.should_prune():
                            raise optuna.TrialPruned()
                        
            pbar_graphs.update(1)

    # Return the average S_value across all graphs
    mean_s_value = np.mean(res)

    # Log metrics for current trial
    mlflow.log_metric("mean_s_value", mean_s_value)

    return mean_s_value


# Main execution when script is run directly
if __name__ == "__main__":
    # Set up MLflow experiment
    experiment_name = "kissing_symmetry_optimization"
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
        pruner=pruner,
    )

    # Number of trials to run
    n_trials = 1000

    # Run the optimization with MLflow callback and progress bar
    print(f"Starting optimization with {n_trials} trials...")
    study.optimize(
        objective,
        n_trials=n_trials,
        callbacks=[mlflow_callback],
        show_progress_bar=True,
        n_jobs=2,
    )

    # Print the best parameters
    print("Best trial:")
    best_trial = study.best_trial
    print(f"  Value: {best_trial.value}")
    print("  Params: ")
    for key, value in best_trial.params.items():
        print(f"    {key}: {value}")

    # Create output directory if it doesn't exist
    output_dir = os.path.join(PROJECT_ROOT, "kissing_hyperopt")
    os.makedirs(output_dir, exist_ok=True)

    # Save the best parameters to a file in the output directory
    best_params = study.best_params
    best_params_path = os.path.join(output_dir, "best_kissing_params.pkl")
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
        mlflow.log_metric("best_mean_s_value", best_trial.value)

        # Save best parameters as artifact
        mlflow.log_artifact(best_params_path)

        # Optional: Generate visualizations
        from optuna.visualization import (
                plot_optimization_history,
                plot_param_importances,
            )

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
