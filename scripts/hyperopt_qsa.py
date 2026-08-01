#!/usr/bin/env python3
import os
import sys
import optuna

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the QSA algorithm
from src.qsa.opt import QSA  # noqa: E402
from src.utils.objective import hungarian_decode_feasible  # noqa: E402

import hyperopt_common as hc  # noqa: E402

# Set from the CLI in __main__; module level so objective() can read them.
# The default is the adopted V2 objective S'; --metric s is the V1 variant.
METRIC = "sprime"
DATA_DIR = "data/training/"

# get_all_files lives in hyperopt_common so all four searches enumerate the
# training graphs in the same deterministic order.
get_all_files = hc.get_all_files


# Number of trials to run
N_TRIALS = 500
SEED = 42

# A cap high enough never to bind, so QSA stops on its own convergence test
# rather than on a budget granted by whoever wrote the search space. Frank-Wolfe
# is a descent method with a relative-change stopping test, so its convergence
# axis is `tol`, not the iteration count -- which is why `tol` is tuned below and
# this is merely a backstop. Persisted into the pickle and read by run_qsa.py, so
# tuning and evaluation cannot disagree.
MAX_ITER = 100_000

# Independent restarts inside one evaluation, best-of-``RUNS`` on the objective.
# 4, matching the annealing, tabu and population families: the inner restart
# count is compute handed to a method, and QSA's used to be 1 in both tuning and
# evaluation -- self-consistent, but a quarter of the budget SA was given.
# Persisted into the pickle and read by run_qsa.py.
RUNS = 4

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
    # Barycenter initialisation is deterministic, so its restarts return the
    # identical answer and only the random initialisations can use the budget.
    # Collapsing them is not a budget advantage -- there is nothing to be best of.
    runs = 1 if params["init_method"] == "barycenter" else params["n_runs"]

    best = float("inf")
    for run in range(runs):
        qsa = QSA(
            max_iter=params["max_iter"],
            tol=params["tol"],
            rng=seed + run,
            verbose=0,
        )

        result = qsa.solve(A=A, c=params["c"], P0=params["init_method"])

        # Extract the doubly stochastic matrix P
        P_ds = result["P"]

        # Round to a permutation, falling back to a diagonal-forbidden assignment
        # if the relaxation has collapsed onto the identity -- which under B = A
        # is the global optimum of the unbounded objective, not a rare accident.
        P = hungarian_decode_feasible(P_ds)

        # Score against the configured objective (S or S'); the >n/2 fixed-point
        # rejection that drives tuning away from the collapse is applied inside
        # objective_score.
        best = min(best, hc.objective_score(A, P, metric=metric))

    return best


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
        # Frank-Wolfe stops when the relative change falls below `tol`, so this
        # is QSA's convergence axis -- the analogue of the iteration budget the
        # tabu search tunes. Fixing it at 1e-8, as V1 did, fixes how hard QSA is
        # allowed to try; tuning it lets the search decide, which is what every
        # other method's budget parameter now does.
        "tol": trial.suggest_float("tol", 1e-10, 1e-4, log=True),
        "max_iter": MAX_ITER,
        "n_runs": RUNS,
    }

    # Everything the runner needs, budget included, so the pickle and the search
    # cannot disagree about what was tuned.
    trial.set_user_attr("resolved_params", params)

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
