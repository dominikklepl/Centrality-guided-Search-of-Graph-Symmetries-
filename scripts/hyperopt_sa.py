#!/usr/bin/env python3
import os
import sys
import numpy as np
import optuna

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the annealing algorithm and utilities
from src.annealing.sa import annealing  # noqa: E402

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

# Set in __main__ from the CLI: the stratified graph batches and the size of the
# pool that evaluates one batch. See hyperopt_common's module docstring for why
# the cores go here rather than into concurrent trials.
BATCHES = []
GRAPH_WORKERS = 1
# Aggregation convention for the per-graph objective values; see hc.graph_weight.
WEIGHTING = "graph"
# How the fixed-point collapse is kept out of the search; overwritten from the
# CLI in __main__. See hyperopt_common.fold_results.
FEASIBILITY = "constraint"


# SA's stopping protocol (adopted 2026-08-01): a cap high enough never to bind
# plus a stagnation stop, so runtime is a reported property of the method rather
# than a budget granted by whoever wrote the search space.
#
# The patience sweep found no plateau even at 320000 steps; 40000 is where the
# per-rung gain falls below ~1%. The cap is nominal -- at patience 40000 the
# stop fires long before 1e6 -- and the cooling law T = Tmax / log(5 + step)
# depends on the step index alone, never on the total, so a patience stop does
# not alter the schedule of any step that did run.
#
# Both arms take the same values, so guidance cannot buy budget. Persisted into
# the pickle and read by the runner, so tuning and evaluation cannot disagree.
STEPS = 1_000_000
PATIENCE = 40_000

def evaluate_graph(A, params, metric):
    """One graph, one configuration -- the unit of work handed to a worker.

    Pure by construction: every input is an argument rather than a module global,
    so the function behaves identically in-process and under any start method.
    """
    # Run annealing. runs=4 matches the guided variant's budget: SGSA is run with
    # centrality_type="all", which anneals once per centrality (eigenvector,
    # betweenness, degree, clustering) and keeps the best of the four. Without
    # runs=4 here the unguided baseline would get a quarter of the search budget
    # and no best-of-4 selection, so "SA vs SGSA" would not isolate the guidance.
    best_state, _ = annealing(
        a=A,
        b=None,
        temp=params["temp"],
        steps=STEPS,
        patience=PATIENCE,
        runs=4,
        # Admissibility as a search-space constraint, not a post-hoc verdict:
        # the annealer never accepts a state above the cap, so the trial
        # constraint below can only ever confirm what the search enforced.
        fp=hc.max_fixed_points(A.shape[0]),
    )

    # `(value, collapse violation)`. The value is the honest metric even when
    # the solution collapsed; keeping the collapse out of the search is the
    # constraint's job, not the score's. Evaluation applies neither.
    return hc.score_and_violation_from_perm(A, best_state, metric=metric)


def objective(trial):
    """Objective function for hyperparameter optimization."""
    # Define the hyperparameters to optimize
    # Bounds default to 1e-5..1e-1 and are overridable with SYM_TEMP_MIN /
    # SYM_TEMP_MAX; see hyperopt_common.temp_range.
    t_lo, t_hi = hc.temp_range()
    params = {
        "temp": trial.suggest_float("temp", t_lo, t_hi, log=True),
    }

    # The budget travels with the tuned configuration, so the runner cannot
    # evaluate at a different one than the search selected under.
    params["steps"] = STEPS
    params["patience"] = PATIENCE
    trial.set_user_attr("resolved_params", params)

    # One stratified batch at a time, each batch evaluated across GRAPH_WORKERS
    # processes. Pruning is checked between batches, so a hopeless configuration
    # still dies early -- but on a balanced sample of every graph family rather
    # than on whichever family happens to come first in the enumeration. The old
    # loop reported every 5 graphs, which with Hyperband meant most trials were
    # judged on the smallest BA graphs alone.
    res = []
    # The graphs behind `res`, in the same order, so the trial value can weight
    # them. Kept explicitly rather than re-deriving from BATCHES because a
    # pruned trial has seen only a prefix of the batches.
    seen = []
    for step, batch in enumerate(BATCHES, start=1):
        tasks = [(A, params, METRIC) for A in batch]
        res.extend(hc.map_graphs(evaluate_graph, tasks, GRAPH_WORKERS))
        seen.extend(batch)

        # No prune check after the final batch: the trial is finished, and
        # pruning it there would discard a complete observation.
        value, constraint, cstats = hc.fold_results(res, seen, WEIGHTING, FEASIBILITY)
        # Recorded every batch, not only at the end, so a pruned trial still
        # tells the sampler whether it was collapsing.
        hc.record_constraint(trial, constraint, cstats)

        if step < len(BATCHES):
            trial.report(value, step)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return value


# Main execution when script is run directly
if __name__ == "__main__":
    cfg = hc.parse_args("sa", default_trials=N_TRIALS, default_seed=SEED)
    METRIC = cfg.metric
    WEIGHTING = cfg.weighting
    FEASIBILITY = cfg.feasibility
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

    # cfg.trials is a total, not an increment: this search may be a
    # continuation resubmission into an existing journal. See
    # hyperopt_common.remaining_trials.
    todo = hc.remaining_trials(cfg, study)
    print(f"  trials    : {todo} remaining of {cfg.trials} target")

    study.optimize(
        objective,
        n_trials=todo,
        n_jobs=cfg.n_jobs,
        show_progress_bar=cfg.n_jobs == 1,
    )

    hc.save_best(cfg, study, notes="Run with `--metric sprime` to tune against the fixed-point-normalised score.")
    print("Optimization complete!")
