#!/usr/bin/env python
"""Component ablation of the adopted SGBASIN configuration.

Which part of BASIN carries its margin over QSA -- learned embeddings, the
regularisation terms, or the discretisation. This runs the adopted guided configuration
(`hyperparameters/basin_centrality_hyperopt/best_params.pkl`, mean rank 6.00 on
the test set against plain BASIN's 7.00, so it is the arm worth explaining) and
one leave-one-out variant per component, on the same graphs with the same
restart seeds, and writes one row per (arm, graph).

Which terms are live is a property of the arm, not of BASIN. The tuner
switched a different one off in each:

    term            plain BASIN        SGBASIN (ablated here)
    lambda_ortho    0.0    -- moot     3.8378e-05, ortho_form='auto'
    lambda_l2       2.07e-06           0.0        -- moot

So `no_l2` is *identical to the reference by construction* here and is refused
rather than run; the plain arm's `no_ortho` would be the same. This is reported,
not hidden -- a regulariser the search set to zero is an ablation result.

Pairing: every arm draws the same restart seeds as the reference via
`restart_seed`, so the arms are matched per graph and a paired test is valid.

    # smoke, one cell
    python scripts/basin_ablation.py --arms reference,no_centrality \
        --graph-type MMM --limit 3

    # a shard of the full test set
    python scripts/basin_ablation.py --num-tasks 16 --task-index 0
"""
import argparse
import csv
import multiprocessing
import os
import pickle
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.basin.opt import BASIN, multi_restart  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402
from src.utils.experiment_utils import (  # noqa: E402
    get_all_test_files,
    hyperparams_path,
    restart_seed,
    shard_cells,
)
from src.utils.objective import (  # noqa: E402
    guidance_matrices,
    mixture_weights,
    symmetry_metrics,
)

#: One entry per ablation arm. The value is applied on top of the resolved
#: reference config; `m` may be a callable of n, since the embedding-dimension
#: arms are only meaningful relative to the graph.
ARMS = {
    # The adopted SGBASIN configuration, re-run here rather than lifted from
    # `solutions_v2/basin_centrality` so every arm shares one code path and one
    # restart count -- an ablation whose reference came from a different
    # invocation compares two things at once.
    "reference": {},
    # The user's arm: guidance off, everything else as tuned. This is *not*
    # plain BASIN -- the rest of the configuration was selected with the
    # centrality term present, so the contrast isolates the term, not the
    # tuning.
    "no_centrality": {"centrality_loss_weight": 0.0},
    "no_fixed_point": {"fixed_point_penalty_weight": 0.0},
    "no_dstoch": {"gamma": 0.0},
    "no_ortho": {"lambda_ortho": 0.0},
    "no_l2": {"lambda_l2": 0.0},
    # Embedding dimension, as a curve rather than a pair of removals. Plain
    # BASIN's retuned m is 2007; the guided pickle that anchored the first
    # ablation had 4668, and that difference is what the "the plain search never
    # visited the winning region" reading rests on -- so the curve has to span
    # both and be read as a response surface, not as two ablations. `m_small`
    # and `m_equal_n` stay relative to n, since capacity below the graph size is
    # only meaningful per graph.
    "m_equal_n": {"m": lambda n: n},
    "m_small": {"m": lambda n: max(2, n // 4)},
    "m_500": {"m": 500},
    "m_1000": {"m": 1000},
    "m_4000": {"m": 4000},
    "m_4668": {"m": 4668},
    # Discretisation: the plain Hungarian assignment alone, which is QSA's
    # rounding.
    "rounding_hungarian": {"rounding": "hungarian"},
}

#: Arms whose override is already the reference value, so running them would
#: burn compute to reproduce the reference row. Filled in at load time from the
#: pickle rather than hard-coded, because it is a fact about the tuned
#: configuration and would change if the configuration did.
def _moot_arms(config):
    moot = {}
    for arm, overrides in ARMS.items():
        if not overrides:
            continue
        same = all(
            not callable(v) and config.get(k) == v for k, v in overrides.items()
        )
        if same:
            moot[arm] = ", ".join(f"{k} is already {v}" for k, v in overrides.items())
    return moot


def load_reference_config(method="basin_centrality"):
    """A tuned BASIN config, resolved exactly as `run_basin.py` resolves it.

    `method` picks which arm's pickle anchors the ablation. It matters more than
    it looks: the six components are removed *from* this
    configuration, so an ablation anchored on SGBASIN measures what each
    component contributes to a configuration that was selected with the
    centrality term present -- which is the right question only while SGBASIN is
    a reported method. With plain BASIN reported and SGBASIN an ablation row,
    the anchor is `basin`, and `no_centrality` drops out on its own via
    `_moot_arms` (the plain config has `centrality_weight` 0).
    """
    path = hyperparams_path(method)
    with open(path, "rb") as f:
        params = pickle.load(f)

    if "m" in params:
        m_param = params["m"] if params.get("m_is_ratio", True) else int(params["m"])
    else:
        m_param = (params.get("m_float", 10) if params.get("m_is_ratio", True)
                   else int(params.get("m_int", 10)))

    config = {
        "m": m_param,
        "gamma": params.get("gamma", 0.1) if params.get("constrain_dstoch", True) else 0.0,
        "learning_rate": params.get("learning_rate", 0.01),
        "fixed_point_penalty_weight": params.get("fixed_point_penalty_weight", 100.0),
        "beta": params.get("beta", 0.1),
        "lambda_l2": params.get("lambda_l2", 0.01) if params.get("constrain_l2", True) else 0.0,
        "lambda_ortho": params.get("lambda_ortho", 0.01) if params.get("constrain_ortho", True) else 0.0,
        "ortho_form": params.get("ortho_form", "column"),
        "rounding": "standard",
        "scheduler_factor": params.get("scheduler_factor", 0.1) if params.get("use_scheduler", True) else None,
        "scheduler_patience": params.get("scheduler_patience", 10) if params.get("use_scheduler", True) else 100,
        "init_method": params.get("init_method", "random"),
        "centrality_loss_weight": params.get("centrality_weight", 0.0),
    }
    return config, params


def arm_config(base, arm, n):
    """`base` with this arm's single component removed, resolved at size `n`."""
    config = dict(base)
    for key, value in ARMS[arm].items():
        config[key] = value(n) if callable(value) else value
    if config["m"] is not None and not isinstance(config["m"], float):
        config["m"] = int(config["m"])
    return config


def run_arm(A, config, params, arm, steps, restarts, inner_runs, graph_file,
            graph_idx, base_seed):
    """One arm on one graph: `restarts` recorded restarts, best kept on S'."""
    guidance = None
    if config["centrality_loss_weight"] > 0.0:
        guidance = [
            torch.tensor(M, dtype=torch.float32)
            for M in guidance_matrices(
                A,
                params["centrality_type"],
                inner_runs,
                mixture_weights(params),
                params.get("centrality_division_constant", 1.0),
            )
        ]

    rng = np.random.default_rng(restart_seed(graph_file, graph_idx, 0, base_seed))
    seeds = rng.integers(0, 2 ** 32, size=restarts)

    best = None
    t0 = time.time()
    for run_seed in seeds:
        optimizer = BASIN(
            A=A,
            use_GPU=torch.cuda.is_available() and os.environ.get("BASIN_USE_GPU") != "0",
            max_iter=steps,
            seed=int(run_seed),
            **config,
        )
        P, _, _ = multi_restart(
            optimizer=optimizer,
            num_restarts=inner_runs,
            centrality_matrix=guidance,
            seed=int(run_seed),
            verbose=False,
        )
        metrics = symmetry_metrics(A, np.asarray(P))
        if best is None or metrics["S_prime"] < best["S_prime"]:
            best = metrics
    elapsed = time.time() - t0

    return {
        "arm": arm,
        "S_prime": best["S_prime"],
        "S": best["S"],
        "D": best["D"],
        "fixed_points": best["fixed_points"],
        "n": best["n"],
        "seconds": round(elapsed, 3),
        "m": config["m"],
        "centrality_loss_weight": config["centrality_loss_weight"],
        "fixed_point_penalty_weight": config["fixed_point_penalty_weight"],
        "gamma": config["gamma"],
        "lambda_l2": config["lambda_l2"],
        "lambda_ortho": config["lambda_ortho"],
        "rounding": config["rounding"],
    }


def _init_worker():
    """One torch thread per worker -- torch caches its intraop count at import
    and does not always read OMP_NUM_THREADS, so 32 workers would otherwise each
    start 64 threads (see run_basin.py)."""
    torch.set_num_threads(1)


def _run_task(task):
    (graph_type, graph_file, graph_idx, arm, base, params, steps, restarts,
     inner_runs, seed) = task
    with open(graph_file, "rb") as f:
        A = np.asarray(pickle.load(f)[graph_idx])
    row = run_arm(A, arm_config(base, arm, A.shape[0]), params, arm, steps,
                  restarts, inner_runs, graph_file, graph_idx, seed)
    row.update(graph_type=graph_type, graph_file=graph_file,
               graph_index=graph_idx)
    return row


FIELDS = ["arm", "graph_type", "graph_file", "graph_index", "n", "S_prime", "S",
          "D", "fixed_points", "seconds", "m", "centrality_loss_weight",
          "fixed_point_penalty_weight", "gamma", "lambda_l2", "lambda_ortho",
          "rounding"]


def done_keys(path):
    """(arm, file, index) already written, so a resubmitted shard resumes."""
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {(r["arm"], r["graph_file"], int(r["graph_index"]))
                for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="all",
                    help="comma-separated arm names, or 'all' (default)")
    ap.add_argument("--graph-type", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="graphs per cell, for smoke tests")
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--steps", type=int, default=None,
                    help="max_iter; defaults to the pickle's")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-tasks", type=int, default=1)
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None,
                    help="processes; defaults to available_cores()")
    ap.add_argument("--out", default=None)
    ap.add_argument("--reference-method", default="basin_centrality",
                    help="which tuned pickle the arms are removed from "
                         "(basin | basin_centrality); see load_reference_config")
    ap.add_argument("--list-arms", action="store_true")
    args = ap.parse_args()

    base, params = load_reference_config(args.reference_method)
    moot = _moot_arms(base)

    if args.list_arms:
        for arm in ARMS:
            note = f"  MOOT: {moot[arm]}" if arm in moot else ""
            print(f"{arm}{note}")
        return

    requested = list(ARMS) if args.arms == "all" else args.arms.split(",")
    unknown = [a for a in requested if a not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arm(s): {unknown}; known: {list(ARMS)}")
    arms, skipped = [], []
    for a in requested:
        (skipped if a in moot else arms).append(a)
    for a in skipped:
        print(f"skipping arm '{a}': identical to reference ({moot[a]})")
    if not arms:
        raise SystemExit("every requested arm is moot for this configuration")

    steps = args.steps if args.steps is not None else int(params.get("max_iter", 4000))
    inner_runs = int(params.get("n_runs", 1))

    out = args.out or os.path.join(
        PROJECT_ROOT, "results", "basin_ablation",
        f"basin_ablation_shard{args.task_index}of{args.num_tasks}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    already = done_keys(out)

    all_files = get_all_test_files(args.graph_type)
    cells = shard_cells(all_files, args.num_tasks, args.task_index)
    print(f"reference={args.reference_method} "
          f"arms={arms} steps={steps} inner_runs={inner_runs} "
          f"restarts={args.restarts} cells={len(cells)} out={out} "
          f"resuming_from={len(already)} rows")

    # One task = one (graph, arm). Parallelising over tasks rather than over
    # cells is safe here because this script owns its own CSV -- there is no
    # per-cell timing file for two workers to overwrite, which is what forces
    # `run_basin.py` to shard by cell.
    tasks = []
    for graph_type, graph_file in cells:
        with open(graph_file, "rb") as gf:
            graphs = pickle.load(gf)
        indices = sorted(graphs)[:args.limit] if args.limit else sorted(graphs)
        for graph_idx in indices:
            for arm in arms:
                if (arm, graph_file, graph_idx) not in already:
                    tasks.append((graph_type, graph_file, graph_idx, arm,
                                  base, params, steps, args.restarts,
                                  inner_runs, args.seed))
    workers = args.workers if args.workers is not None else available_cores()
    workers = max(1, min(workers, len(tasks))) if tasks else 1
    print(f"{len(tasks)} task(s) outstanding on {workers} worker(s)", flush=True)

    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()

        def emit(row):
            writer.writerow(row)
            f.flush()
            print(f"{row['arm']:20s} {os.path.basename(row['graph_file'])}"
                  f"[{row['graph_index']}] S'={row['S_prime']:.6f} "
                  f"F={row['fixed_points']} {row['seconds']:.1f}s", flush=True)

        if workers == 1:
            for task in tasks:
                emit(_run_task(task))
        else:
            with multiprocessing.Pool(workers, initializer=_init_worker) as pool:
                for row in pool.imap_unordered(_run_task, tasks, chunksize=1):
                    emit(row)


if __name__ == "__main__":
    main()
