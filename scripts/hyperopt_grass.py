import os
import sys

import pickle

import numpy as np
import optuna
# from optuna.integration.mlflow import MLflowCallback

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
from src.grass.opt import GRASS, multi_restart  # noqa: E402

# Number of trials to run
N_TRIALS = 500
SEED = 42


def get_all_files(dir="data/training/", specific_type=None, node_size=None):
    """Get all pickle files from the test directory.

    Args:
        dir: Directory to search for data files
        specific_type: Optional string to filter only specific graph types (BA, ER, LRM_ER_rewired)
        node_size: Optional integer to filter only graphs with a specific node size (20, 50, 100)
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
            # Filter by node size if specified
            if node_size is not None:
                size_str = f"nNodes{node_size}"
                if size_str not in pickle_file:
                    continue

            all_files.append(os.path.join(subdir_path, pickle_file))

    return all_files


def run_one_graph(A, optimiser):
    optimiser.reset(A)
    P, S_value, _ = multi_restart(
        optimizer=optimiser, num_restarts=3, seed=SEED, verbose=False
    )

    fixed_points = np.sum(np.diag(P))

    print(f"Fixed points: {fixed_points}, S_value: {S_value}")

    if fixed_points > P.shape[0] / 2:
        return 1000
    else:
        return S_value


def objective(trial):
    params = {
        "m_is_ratio": trial.suggest_categorical("m_is_ratio", [True, False]),
        "constrain_dstoch": trial.suggest_categorical(  # penalty for deviating from double stochasticit matrix
            "constrain_dstoch", [True, False]
        ),
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "init_method": trial.suggest_categorical(
            "init_method", ["random", "barycenter"]
        ),
        "fixed_point_penalty_weight": trial.suggest_float(
            "fixed_point_penalty_weight", 0.01, 10.
        ),
        "beta": trial.suggest_float("beta", 1.0, 200.0),
        "use_scheduler": trial.suggest_categorical("use_scheduler", [True, False]),
        # "eval_mode": trial.suggest_categorical("eval_mode", ["argmax", "hungarian"]),
        "constrain_l2": trial.suggest_categorical(
            "constrain_l2", [True, False]
        ),  # minimize l2 norm of learnable parameters
        "constrain_ortho": trial.suggest_categorical(
            "constrain_ortho", [True, False]
        ),  # minimize orthogonality of learnable parameters
    }

    if params["m_is_ratio"]:
        params["m"] = trial.suggest_float("m_float", 1.0, 50.0)
    else:
        params["m"] = trial.suggest_int("m_int", 1, 5000)

    if params["use_scheduler"]:
        params["scheduler_factor"] = trial.suggest_float("scheduler_factor", 0.5, 0.999)
        params["scheduler_patience"] = trial.suggest_int("scheduler_patience", 1, 20)

    if params["constrain_dstoch"]:
        params["gamma"] = trial.suggest_float("gamma", 1e-4, 1.0, log=True)
    if params["constrain_l2"]:
        params["lambda_l2"] = trial.suggest_float("lambda_l2", 1e-5, 1.0, log=True)
    if params["constrain_ortho"]:
        params["lambda_ortho"] = trial.suggest_float(
            "lambda_ortho", 1e-5, 1.0, log=True
        )

    # Initialize the GRASS optimizer with proper parameter handling
    optimiser = GRASS(
        A=np.zeros(
            (10, 10)
        ),  # a dummy to initialize the optimiser, gets replaced with reset
        m=params.get("m", 10),
        gamma=params.get("gamma", 0.0),
        learning_rate=params.get("learning_rate", 1e-3),
        fixed_point_penalty_weight=params.get("fixed_point_penalty_weight", 0.0),
        beta=params.get("beta", 100.0),
        scheduler_factor=params.get("scheduler_factor", None),
        scheduler_patience=params.get("scheduler_patience", 10),
        eval_mode=params.get("eval_mode", "argmax"),
        lambda_l2=params.get("lambda_l2", 0.0),
        lambda_ortho=params.get("lambda_ortho", 0.0),
        init_method=params.get("init_method", "random"),
        max_iter=1000,
        use_GPU=True,
    )

    files = get_all_files(dir="data/training/")

    # Log the number of files being used for this optimization
    # mlflow.log_metric("num_files", len(files))

    res = []
    for f in files:
        with open(f, "rb") as file:
            data = pickle.load(file)
        for _, A in data.items():
            S_value = run_one_graph(A, optimiser)
            res.append(S_value)
            # Pruning: report intermediate value and check if trial should be pruned
            intermediate_value = np.mean(res)
            trial.report(intermediate_value, len(res))
            if trial.should_prune():
                raise optuna.TrialPruned()

    # Return the average S_value across all graphs
    mean_s_value = np.mean(res)

    # Log metrics for current trial
    # mlflow.log_metric("mean_s_value", mean_s_value)

    return mean_s_value


# Main execution when script is run directly
if __name__ == "__main__":
    # Set up MLflow experiment
    experiment_name = "grass_optimization"
    # mlflow.set_experiment(experiment_name)

    # Create output directory if it doesn't exist
    output_dir = os.path.join(PROJECT_ROOT, "hyperparameters", "grass_hyperopt")
    os.makedirs(output_dir, exist_ok=True)

    print("==== Starting GRASS hyperparameter optimization ====")

    # Create MLflow callback for Optuna
    # mlflow_callback = MLflowCallback(
    #     tracking_uri=mlflow.get_tracking_uri(),
    #     metric_name="mean_s_value",
    #     create_experiment=False,
    #     mlflow_kwargs={"nested": True},
    # )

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
        # callbacks=[mlflow_callback],
        show_progress_bar=True,
    )

    # Print the best parameters
    print("Best trial:")
    best_trial = study.best_trial
    print(f"  Value: {best_trial.value}")
    print("  Params: ")
    for key, value in best_trial.params.items():
        print(f"    {key}: {value}")

    # Save the best parameters to a file in the output directory
    best_params = study.best_params
    best_params_path = os.path.join(output_dir, "best_params.pkl")
    with open(best_params_path, "wb") as f:
        pickle.dump(best_params, f)
    print(f"Best parameters saved to '{best_params_path}'")

    # End the current MLflow run
    # mlflow.end_run()

    # Start a new MLflow run to log the best model
    # with mlflow.start_run(run_name="best_grass_model"):
    #     # Log best parameters
    #     for key, value in best_params.items():
    #         mlflow.log_param(key, value)

    #     # Log best value as metric
    #     mlflow.log_metric("best_mean_s_value", best_trial.value)

    #     # Save best parameters as artifact
    #     mlflow.log_artifact(best_params_path)

    # Optional: Generate visualizations
    from optuna.visualization import (
        plot_optimization_history,
        plot_param_importances,
    )

    # Plot optimization history
    fig = plot_optimization_history(study)
    fig_path = os.path.join(output_dir, "optimization_history.png")
    fig.write_image(fig_path)
    # mlflow.log_artifact(fig_path)

    # Plot parameter importances
    fig = plot_param_importances(study)
    fig_path = os.path.join(output_dir, "param_importances.png")
    fig.write_image(fig_path)
    # mlflow.log_artifact(fig_path)

    print("Visualization plots saved.")

    # Create a README for the optimization results
    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, "w") as f:
        f.write("# GRASS Hyperparameter Optimization Results\n\n")
        f.write(f"Best trial value: {best_trial.value}\n\n")
        f.write("## Best Parameters:\n\n")
        for key, value in best_trial.params.items():
            f.write(f"- {key}: {value}\n")
        f.write(
            "\n\nUse these parameters in the `multi_restarts()` function in `src/grass/opt.py`\n"
        )

        # mlflow.log_artifact(readme_path)

    print("Optimization process finished!")
