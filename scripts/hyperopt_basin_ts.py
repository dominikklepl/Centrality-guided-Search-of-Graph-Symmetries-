#!/usr/bin/env python3
"""Hyperparameter search for BASIN-TS, the memetic arm.

Two departures from the other searches, both because this method is a
composition of two already-tuned ones rather than a new algorithm:

1. **The space is narrowed to what the composition changes.** The structural
   BASIN penalties -- gamma, lambda_l2, lambda_ortho, the scheduler, the
   initialisation and the embedding parametrisation -- are frozen at the
   adopted BASIN configuration. What is searched is the five quantities whose
   right value plausibly moves when BASIN stops being an endpoint and becomes a
   front end: the descent budget, the descent's learning rate, the softmax
   temperature, the fixed-point penalty, the embedding dimension, and the three
   taboo-search knobs. A front end does not need to produce a good permutation,
   only a good region, so the penalty that pushes fixed points out of the
   rounded solution and the budget spent getting there are exactly the terms
   whose tuned values should be expected to move.

2. **The sampler is warm-started** with `enqueue_trial`, at the composition of
   the two adopted configurations and at two variants of it. TPE spends its
   first `n_startup_trials` on random points; seeding the queue with a
   configuration already known to be good means the surrogate is fitted around
   it from the start, and it also guarantees the search cannot return something
   worse than the trivial composition -- that composition is a completed trial.

Run:
    python scripts/hyperopt_basin_ts.py --metric sprime --weighting graph \\
        --trials 500 --storage runs/optuna/basin_ts_sprime_graph.journal
"""

import os
import pickle
import sys

import numpy as np
import optuna

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.basin.memetic import basin_ts  # noqa: E402

import hyperopt_common as hc  # noqa: E402

METRIC = "sprime"
WEIGHTING = "graph"
DATA_DIR = "data/training/"
N_TRIALS = 500
SEED = 42
BATCHES = []
GRAPH_WORKERS = 1

get_all_files = hc.get_all_files


def _load(method, suffix=""):
    path = os.path.join(
        PROJECT_ROOT, "hyperparameters", f"{method}_hyperopt{suffix}", "best_params.pkl"
    )
    with open(path, "rb") as fh:
        return pickle.load(fh)


#: The adopted configurations of the two components. Read at import so the
#: frozen half of the space and the warm-start points cannot drift apart from
#: the parameters the standalone methods actually run with.
BASIN_BEST = _load("basin")
TABU_BEST = _load("tabu")

#: BASIN parameters held fixed at the adopted values; see the module docstring.
FROZEN = {
    "m_is_ratio": False,
    "gamma": BASIN_BEST.get("gamma", 0.0),
    "lambda_l2": BASIN_BEST.get("lambda_l2", 0.0),
    "lambda_ortho": BASIN_BEST.get("lambda_ortho", 0.0),
    "ortho_form": BASIN_BEST.get("ortho_form", "column"),
    "scheduler_factor": BASIN_BEST.get("scheduler_factor"),
    "scheduler_patience": BASIN_BEST.get("scheduler_patience", 10),
    "init_method": BASIN_BEST.get("init_method", "random"),
    # Fixed rather than searched: the wide pool is a superset of the standard
    # one under the same S' criterion, so a boolean here would be searching a
    # dominated alternative. Its contribution is measured separately by running
    # plain BASIN with --rounding wide.
    "rounding": "wide",
}


def evaluate_graph(A, params, metric, seed):
    """One graph, one configuration. Pure, so it is safe under `spawn`."""
    perm, _, _ = basin_ts(A, params, seed=seed)
    return hc.objective_score_from_perm(A, perm, metric=metric)


def _resolve(trial):
    params = dict(FROZEN)
    params.update(
        {
            # BASIN, as a front end
            "max_iter": trial.suggest_int("max_iter", 100, 2000, log=True),
            "learning_rate": trial.suggest_float(
                "learning_rate", 1e-5, 1e-2, log=True
            ),
            "beta": trial.suggest_float("beta", 1.0, 200.0),
            "fixed_point_penalty_weight": trial.suggest_float(
                "fixed_point_penalty_weight", 0.01, 10.0
            ),
            "m": trial.suggest_int("m_int", 1, 5000),
            # Taboo-search refinement. The lower bound of refine_iterations is
            # deliberately far below the tuned standalone budget: refinement
            # from a good start should need less, and the trade-off against
            # max_iter is the point of the search.
            "refine_iterations": trial.suggest_int(
                "refine_iterations", 100, 40000, log=True
            ),
            "tenure_lo_ratio": trial.suggest_float("tenure_lo_ratio", 0.3, 1.5),
            "tenure_span": trial.suggest_float("tenure_span", 0.0, 0.6),
        }
    )
    return params


def objective(trial):
    params = _resolve(trial)
    trial.set_user_attr("resolved_params", params)

    res, seen = [], []
    for step, batch in enumerate(BATCHES, start=1):
        tasks = [(A, params, METRIC, SEED) for A in batch]
        res.extend(hc.map_graphs(evaluate_graph, tasks, GRAPH_WORKERS))
        seen.extend(batch)
        if step < len(BATCHES):
            trial.report(hc.aggregate(res, seen, WEIGHTING), step)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return hc.aggregate(res, seen, WEIGHTING)


def warm_starts():
    """Points enqueued before the search proper, in `suggest_*` name space.

    1. The trivial composition: the adopted BASIN configuration as a front end,
       at run_basin.py's descent budget, refined with the adopted taboo-search
       parameters. This is the configuration BASIN-TS would have if it were
       never tuned, so making it trial 0 sets the floor the search improves on.
    2. The same with a tenth of the descent budget, which is the cheap-front-end
       hypothesis: if the region matters more than the permutation, most of the
       2000 Adam steps are wasted and the time is better spent refining.
    3. The same as (1) with a fixed-point penalty an order of magnitude larger.
       The adopted BASIN value, 0.20, sits just above the collapse threshold
       documented in `src/basin/opt.py`; with a taboo search downstream that is
       free to reintroduce fixed points where they pay under S', a front end
       biased hard against them is a different and plausible operating point.
    """
    base = {
        "max_iter": 2000,
        "learning_rate": BASIN_BEST["learning_rate"],
        "beta": BASIN_BEST["beta"],
        "fixed_point_penalty_weight": BASIN_BEST["fixed_point_penalty_weight"],
        "m_int": int(BASIN_BEST["m"]),
        "refine_iterations": int(TABU_BEST["iterations"]),
        "tenure_lo_ratio": TABU_BEST["tenure_lo_ratio"],
        "tenure_span": TABU_BEST["tenure_span"],
    }
    return [
        base,
        {**base, "max_iter": 200},
        {**base, "fixed_point_penalty_weight": 5.0},
    ]


if __name__ == "__main__":
    cfg = hc.parse_args("basin_ts", default_trials=N_TRIALS, default_seed=SEED)
    METRIC = cfg.metric
    WEIGHTING = cfg.weighting
    DATA_DIR = cfg.data_dir
    SEED = cfg.seed

    print("==== basin_ts hyperparameter search ====")
    print(f"  objective : {cfg.metric}")
    print(f"  weighting : {cfg.weighting}")
    print(f"  trials    : {cfg.trials}")
    print(f"  storage   : {cfg.storage or 'in-memory'}")
    print(f"  output    : {cfg.output_dir}")
    print(f"  frozen    : {FROZEN}")

    BATCHES = hc.load_graph_batches(dir=cfg.data_dir, n_batches=cfg.prune_batches)
    GRAPH_WORKERS = cfg.graph_workers
    print(f"  graphs    : {sum(len(b) for b in BATCHES)} in "
          f"{len(BATCHES)} batches of {[len(b) for b in BATCHES]}")
    print(f"  workers   : {GRAPH_WORKERS} per batch ({hc.start_method()} start)")

    study = hc.build_study(cfg)

    # Only on a fresh study: enqueueing on every resubmission would re-run the
    # same three points after a walltime kill instead of continuing the search.
    if not study.trials:
        for point in warm_starts():
            study.enqueue_trial(point)
        print(f"  warm start: {len(warm_starts())} trials enqueued")
    else:
        print(f"  resuming  : {len(study.trials)} trials already recorded")

    study.optimize(
        objective,
        n_trials=cfg.trials,
        n_jobs=cfg.n_jobs,
        show_progress_bar=cfg.n_jobs == 1,
    )

    hc.save_best(
        cfg,
        study,
        notes=(
            "Memetic arm: BASIN supplies the starting permutation for a robust "
            "taboo search. The BASIN penalties not listed above are frozen at "
            "the adopted BASIN configuration; see scripts/hyperopt_basin_ts.py."
        ),
    )
    print("Optimization complete!")
