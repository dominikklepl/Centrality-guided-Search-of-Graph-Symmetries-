#!/usr/bin/env python3
import os
import sys
import numpy as np
import optuna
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

# Set in __main__ from the CLI: the stratified graph batches and the size of the
# pool that evaluates one batch. See hyperopt_common's module docstring for why
# the cores go here rather than into concurrent trials.
BATCHES = []
GRAPH_WORKERS = 1
# Aggregation convention for the per-graph objective values; see hc.graph_weight.
WEIGHTING = "graph"


def evaluate_graph(A, params, metric, seed):
    """One graph, one configuration -- the unit of work handed to a worker.

    Pure by construction: every input is an argument rather than a module global,
    so the function behaves identically in-process and under any start method.
    The seed is passed explicitly for the same reason -- it used to be read from
    the module-level SEED, which a spawned worker would not have seen.
    """
    qsa = QSA(max_iter=params.get("max_iter", 30000), tol=1e-8, rng=seed, verbose=0)

    result = qsa.solve(A=A, c=params["c"], P0=params["init_method"])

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
    return hc.objective_score(A, P, metric=metric)


def objective(trial):
    """Objective function for hyperparameter optimization."""
    # Define the hyperparameters to optimize
    # `c` is the diagonal penalty added to the Frank-Wolfe gradient
    # (grad = -2 A P A + diag(c)), so it is what discourages P from placing mass
    # on the diagonal, i.e. from fixing points. The submitted search bounded it
    # at [1, 30] and the S'-tuned rerun settled at c = 1.0044 -- flat against the
    # floor, which means the bound chose the value rather than the data.
    # Overridable so the floor can be pushed toward the c -> 0 limit (no diagonal
    # penalty at all); below 1 the interesting variation is in orders of
    # magnitude, so the scale switches to logarithmic there.
    c_min = float(os.environ.get("SYM_QSA_C_MIN", 1.0))
    c_max = float(os.environ.get("SYM_QSA_C_MAX", 30.0))
    params = {
        "c": trial.suggest_float("c", c_min, c_max, log=c_min < 1.0),
        "init_method": trial.suggest_categorical(
            "init_method",
            ["barycenter", "random_permutation", "random_doubly_stochastic"],
        ),
    }

    # One stratified batch at a time, each batch evaluated across GRAPH_WORKERS
    # processes. Pruning is checked between batches, so a hopeless configuration
    # still dies early -- but on a balanced sample of every graph family rather
    # than on whichever family happens to come first in the enumeration. The old
    # loop reported every 5 graphs, which with Hyperband meant most trials were
    # judged on the smallest BA graphs alone: 65 of 512 trials completed.
    res = []
    # The graphs behind `res`, in the same order, so the trial value can weight
    # them. Kept explicitly rather than re-deriving from BATCHES because a
    # pruned trial has seen only a prefix of the batches.
    seen = []
    for step, batch in enumerate(BATCHES, start=1):
        tasks = [(A, params, METRIC, SEED) for A in batch]
        res.extend(hc.map_graphs(evaluate_graph, tasks, GRAPH_WORKERS))
        seen.extend(batch)

        # No prune check after the final batch: the trial is finished, and
        # pruning it there would discard a complete observation.
        if step < len(BATCHES):
            trial.report(hc.aggregate(res, seen, WEIGHTING), step)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return hc.aggregate(res, seen, WEIGHTING)


# Main execution when script is run directly
if __name__ == "__main__":
    cfg = hc.parse_args("qsa", default_trials=N_TRIALS, default_seed=SEED)
    METRIC = cfg.metric
    WEIGHTING = cfg.weighting
    DATA_DIR = cfg.data_dir
    SEED = cfg.seed

    print(f"==== {cfg.method} hyperparameter search ====")
    print(f"  objective : {cfg.metric}")
    print(f"  weighting : {cfg.weighting}")
    print(f"  trials    : {cfg.trials}")
    print(f"  storage   : {cfg.storage or 'in-memory'}")
    print(f"  output    : {cfg.output_dir}")

    BATCHES = hc.load_graph_batches(dir=cfg.data_dir, n_batches=cfg.prune_batches)
    GRAPH_WORKERS = cfg.graph_workers
    print(f"  graphs    : {sum(len(b) for b in BATCHES)} in "
          f"{len(BATCHES)} batches of {[len(b) for b in BATCHES]}")
    print(f"  workers   : {GRAPH_WORKERS} per batch ({hc.start_method()} start)")
    print(f"  pruner    : {cfg.pruner}")

    study = hc.build_study(cfg)

    study.optimize(
        objective,
        n_trials=cfg.trials,
        n_jobs=cfg.n_jobs,
        show_progress_bar=cfg.n_jobs == 1,
    )

    hc.save_best(cfg, study, notes="Run with `--metric sprime` to tune against the fixed-point-normalised score.")
    print("Optimization complete!")
