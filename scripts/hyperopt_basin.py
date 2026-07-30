import os
import sys

import pickle

import numpy as np
import optuna

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.basin.opt import BASIN, multi_restart  # noqa: E402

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


def run_one_graph(A, optimiser):
    optimiser.reset(A)
    P, S_value, _ = multi_restart(
        optimizer=optimiser, num_restarts=1, seed=SEED, verbose=False
    )

    # multi_restart already returns S, but rescoring here keeps the objective
    # selectable (S vs S') and applies the V1 >n/2 fixed-point rejection.
    return hc.objective_score(A, P, metric=METRIC)


def objective(trial):
    # Every penalty weight is searched unconditionally, on a log scale whose floor
    # (1e-6) is small enough to be equivalent to switching the penalty off. The
    # submitted search gated each weight behind its own boolean
    # (`constrain_dstoch`, `constrain_l2`, `constrain_ortho`, `use_scheduler`),
    # which made the space conditional. TPE models conditional spaces poorly, and
    # the resulting best_params silently omitted `lambda_ortho` and both scheduler
    # parameters, so the pickle did not describe a complete configuration. The
    # manuscript describes all penalty weights as tuned, so this makes code and
    # text agree.
    #
    # `m_is_ratio` is the one categorical kept, because it is not an on/off switch
    # for a penalty but a structural choice: a float `m` makes BASIN set
    # m = round(ratio * n) (see `init_with_adjacency`), so the embedding dimension
    # scales with the graph, whereas an int pins one absolute dimension across all
    # sizes. V1 pinned it to `[False]` and never explored the scaling variant,
    # which is how the tuned configuration ended up with m = 4910 at n = 20 as
    # well as at n = 100.
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "init_method": trial.suggest_categorical(
            "init_method", ["random", "barycenter"]
        ),
        "fixed_point_penalty_weight": trial.suggest_float(
            "fixed_point_penalty_weight", 0.01, 10.
        ),
        "beta": trial.suggest_float("beta", 1.0, 200.0),
        # deviation from double stochasticity
        "gamma": trial.suggest_float("gamma", 1e-6, 1.0, log=True),
        # L2 norm of the learnable embeddings
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-6, 1.0, log=True),
        # orthogonality of the learnable embeddings
        "lambda_ortho": trial.suggest_float("lambda_ortho", 1e-6, 1.0, log=True),
        "scheduler_factor": trial.suggest_float("scheduler_factor", 0.5, 0.999),
        "scheduler_patience": trial.suggest_int("scheduler_patience", 1, 20),
        "m_is_ratio": trial.suggest_categorical("m_is_ratio", [True, False]),
    }

    if params["m_is_ratio"]:
        # float -> BASIN reads it as a ratio of n
        params["m"] = trial.suggest_float("m_float", 1.0, 50.0)
    else:
        params["m"] = trial.suggest_int("m_int", 1, 5000)

    # Initialize the BASIN optimizer with proper parameter handling
    optimiser = BASIN(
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
        lambda_l2=params.get("lambda_l2", 0.0),
        lambda_ortho=params.get("lambda_ortho", 0.0),
        init_method=params.get("init_method", "random"),
        # 2000, matching run_basin.py. The submitted search used 1000 while
        # production ran 2000, so the tuned configuration was selected under half
        # the descent budget it is then deployed with -- and the extra 1000
        # iterations are exactly where the fixed-point collapse developed.
        max_iter=2000,
        # umbriel has no GPU nodes (pbsnodes reports ngpus 0/0), so this is
        # opt-in via the environment rather than hard-coded on.
        use_GPU=os.environ.get("BASIN_USE_GPU", "0") == "1",
    )

    files = get_all_files(dir=DATA_DIR)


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


    return mean_s_value


# Main execution when script is run directly
if __name__ == "__main__":
    cfg = hc.parse_args("basin", default_trials=N_TRIALS, default_seed=SEED)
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

    hc.save_best(cfg, study, notes="umbriel has no GPU nodes, so use_GPU is taken from the BASIN_USE_GPU environment variable (default off).")
    print("Optimization complete!")
