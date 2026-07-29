"""Give SA, SGSA, QSA and BASIN the wall-clock budget SGGA spent, per graph.

Why
---
R3 objects that GA/SGGA are criticised for being slow while never having been
tuned. The compute asymmetry is the substantive half of that objection: SGGA
used ~5011 wall-hours over the test set, SA used 1.8. Prose cannot settle it --
measurement can. Each cheap method is restarted here until it has consumed the
same per-graph wall time SGGA did, and the best solution found in that window
is reported.

How the budget is set
---------------------
    budget(graph) = calibration x core_factor x SGGA's V1 Total_Time(graph)

* ``calibration`` corrects for the hardware difference between this machine and
  the (unrecorded) V1 machine. Measured by ``scripts/calibration_factor.py``
  and read from ``runs/budget/calibration.json``; 1.0 if absent.
* ``core_factor`` is the honest knob. SGGA's ``Total_Time`` is *wall* time from
  a run that used ~10 island workers, so its core-seconds are ~10x its wall
  seconds. Every method here runs single-threaded (env.sh pins the BLAS
  threads), so:
      core_factor=1   -> matched on wall-clock; the baselines get ~1/10 of
                         SGGA's core-seconds, i.e. the comparison is
                         conservative in SGGA's favour.
      core_factor=10  -> matched on core-seconds; only affordable for the
                         smaller graphs.
  Whichever is used, the achieved restart count is recorded so a reader can see
  exactly how much computation was actually spent.

Nothing is written to ``solutions/``: results go to a self-contained CSV per
shard under ``--out-dir``.

    python scripts/budget_matched.py --list
    python scripts/budget_matched.py --core-factor 1
"""

import argparse
import csv
import json
import os
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import hyperopt_common as hc  # noqa: E402
import method_runners as mr  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402

METHODS = ("annealing", "annealing_centrality", "qsa", "basin")

# Per-restart iteration counts, as used by the published runs.
STEPS = {"annealing": 30000, "annealing_centrality": 30000, "qsa": 30000,
         "basin": 2000}

FIELDNAMES = [
    "method", "graph_type", "file", "graph_index", "n",
    "budget_s", "elapsed_s", "restarts_done", "core_factor", "calibration",
    "sgga_v1_wall_s", "best_S", "best_S_prime", "best_fixed_points",
    "median_S_prime", "seed", "status",
]


def sgga_budgets(results_csv):
    """{(graph_name, graph_index): SGGA wall seconds} from the committed V1 CSV."""
    out = {}
    prefix, suffix = "ga_cg_time_", ".csv"
    with open(os.path.join(PROJECT_ROOT, results_csv), newline="") as handle:
        for row in csv.DictReader(handle):
            if row["optimization_method"] != "ga_cg":
                continue
            name = row["source_file"]
            if not (name.startswith(prefix) and name.endswith(suffix)):
                continue
            out[(name[len(prefix):-len(suffix)], int(row["Graph_Index"]))] = \
                float(row["Total_Time"])
    return out


def tasks(data_dir, graphs_per_file, budgets):
    """(method, graph_type, path, graph_index, n, sgga_wall) for every cell.

    One graph per test file by default: the budget is wall time, so the cost of
    this experiment is (number of graphs / number of workers) x budget, and
    SGGA's n=100 budget alone is ~8 h.
    """
    out = []
    for path in hc.get_all_files(dir=data_dir):
        graph_name = os.path.splitext(os.path.basename(path))[0]
        graph_type = os.path.basename(os.path.dirname(path))
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        for graph_index in sorted(data.keys())[:graphs_per_file]:
            wall = budgets.get((graph_name, int(graph_index)))
            if wall is None:
                print(f"  no SGGA timing for {graph_name}[{graph_index}], skipping")
                continue
            n = len(data[graph_index])
            for method in METHODS:
                out.append((method, graph_type, path, graph_index, n, wall))
    return out


def run_task(task, budget_scale, seed, params_suffix, max_restarts):
    """Restart one method on one graph until its wall budget is exhausted."""
    method, graph_type, path, graph_index, n, sgga_wall = task
    budget = budget_scale * sgga_wall

    row = {name: "" for name in FIELDNAMES}
    row.update({"method": method, "graph_type": graph_type,
                "file": os.path.relpath(path, PROJECT_ROOT),
                "graph_index": graph_index, "n": n,
                "budget_s": round(budget, 2), "sgga_v1_wall_s": sgga_wall,
                "seed": seed})
    try:
        with open(path, "rb") as handle:
            A = pickle.load(handle)[graph_index]
        params = mr.load_params(method, suffix=params_suffix)

        scores, best = [], None
        start = time.time()
        restarts = 0
        # At least one restart always runs, even if the budget is tiny: a zero
        # -restart row would be indistinguishable from a crash.
        while restarts == 0 or (time.time() - start < budget
                                and restarts < max_restarts):
            perm = mr.run_once(method, A, seed + restarts, params,
                               STEPS[method])
            metrics = hc.symmetry_metrics(A, hc.perm_to_matrix(perm, n))
            scores.append(metrics)
            if best is None or metrics["S_prime"] < best["S_prime"]:
                best = metrics
            restarts += 1
        elapsed = time.time() - start

        row.update({
            "elapsed_s": round(elapsed, 2),
            "restarts_done": restarts,
            "best_S": best["S"],
            "best_S_prime": best["S_prime"],
            "best_fixed_points": best["fixed_points"],
            "median_S_prime": float(np.median([m["S_prime"] for m in scores])),
            "status": "ok",
        })
    except Exception as exc:
        traceback.print_exc()
        row["status"] = f"error: {exc}"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/test/")
    parser.add_argument("--results-csv", default="results/combined_results.csv")
    parser.add_argument("--graphs-per-file", type=int, default=1)
    parser.add_argument("--core-factor", type=float, default=1.0,
                        help="1 = match SGGA's wall time, 10 = match its core-seconds")
    parser.add_argument("--calibration-file", default="runs/budget/calibration.json")
    parser.add_argument("--calibration", type=float, default=None,
                        help="Override the measured hardware factor")
    parser.add_argument("--max-restarts", type=int, default=100000,
                        help="Safety cap; the budget is meant to be the binding limit")
    parser.add_argument("--params-suffix", default="_sprime",
                        help="Hyperparameter directory suffix ('' for the V1 pickles)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out-dir", default="runs/budget")
    parser.add_argument("--tag", default="budget")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    calibration = args.calibration
    if calibration is None:
        path = os.path.join(PROJECT_ROOT, args.calibration_file)
        if os.path.exists(path):
            with open(path) as handle:
                calibration = json.load(handle)["factor"]
            print(f"calibration {calibration:.3f} from {args.calibration_file}")
        else:
            calibration = 1.0
            print(f"no {args.calibration_file}; calibration = 1.0 "
                  "(budgets assume this machine matches the V1 hardware)")

    budget_scale = calibration * args.core_factor
    cells = tasks(args.data_dir, args.graphs_per_file,
                  sgga_budgets(args.results_csv))
    total = sum(budget_scale * cell[5] for cell in cells)
    workers = args.workers or available_cores()

    print(f"{len(cells)} cells ({len(METHODS)} methods x "
          f"{len(cells) // len(METHODS)} graphs)")
    print(f"budget scale : {budget_scale:.3f} "
          f"(calibration {calibration:.3f} x core factor {args.core_factor})")
    print(f"total budget : {total / 3600:.1f} core-hours over {workers} workers "
          f"=> ~{total / 3600 / workers:.1f} h wall")
    if args.list:
        for method, graph_type, path, idx, n, wall in cells:
            print(f"  {method:<22} {os.path.basename(path):<40} "
                  f"[{idx}] n={n:<4} budget={budget_scale * wall / 60:.1f} min")
        return

    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.tag}_core{args.core_factor:g}.csv")

    # One worker per core, one restart at a time inside each: the budget is
    # wall time, so a worker must not share its core with anything else.
    with open(out_path, "w", newline="") as handle, \
            ProcessPoolExecutor(max_workers=workers) as pool:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        futures = {pool.submit(run_task, cell, budget_scale, args.seed,
                               args.params_suffix, args.max_restarts): cell
                   for cell in cells}
        for done, future in enumerate(as_completed(futures), 1):
            row = future.result()
            writer.writerow(row)
            handle.flush()
            print(f"[{done}/{len(cells)}] {row['method']:<22} "
                  f"{os.path.basename(str(row['file'])):<40} "
                  f"restarts={row['restarts_done']} S'={row['best_S_prime']} "
                  f"{row['status']}", flush=True)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
