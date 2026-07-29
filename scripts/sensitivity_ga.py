"""One-at-a-time parameter sensitivity for the centrality-guided GA (SGGA).

Why this exists
---------------
SA, SGSA, QSA and BASIN each got a 500-trial Optuna search. GA and SGGA never
did, because a single SGGA trial over the full training set costs roughly 230
wall-hours -- 500 of those is ~13 years. The published GA/SGGA settings are
therefore the authors' defaults (N=90, k=10, PCX=0.1, PMUT=0.15, steps=100).

Rather than claim a tuning we cannot afford, this script measures how much the
result actually moves when each parameter is varied one at a time around those
defaults. If the spread is small relative to the gap between methods, the
untuned setting is not what produces the reported advantage.

Design choices worth stating in the paper
-----------------------------------------
* **Test graphs.** The grid runs on ``data/test/`` -- the same graphs the
  reported results come from -- so the spread it measures is directly
  comparable to the between-method gaps in the results tables. This is not
  tuning on the evaluation set: no parameter is ever selected from this grid,
  the published configuration stays exactly as published, and the output is a
  robustness statement, not a fit. A grid run on training graphs would have
  answered a question nobody asked, namely how the parameters behave somewhere
  the paper does not report.
* **All three sizes** (n=20, 50, 100). The first pass, on training graphs at
  n=20 and 50 only, could not answer the reviewer's question: on that size
  range the GA-to-SGGA gap is +0.0031, smaller than the largest tuning effect
  in the grid. n=100 is where both of the paper's GA-family claims live, so it
  has to be covered. Measured cost is far below the ~8 h/restart originally
  feared: 50 s at n=20 and 116 s at n=50, so n=100 lands in the minutes.
* **One restart per cell.** Restart-to-restart variance is reported separately
  by the main runs; here we want the parameter effect, and a restart costs the
  same as a whole extra condition.
* **The guidance strength is not a parameter.** ``Mutation.mutate`` weights
  degree and betweenness centrality equally and additively with no coefficient,
  so there is nothing to sweep -- guidance is on (SGGA) or off (GA), which is
  already the paper's comparison.
* Each cell runs in a forked child process. ``islands()`` opens a
  ``multiprocessing.Pool`` it never closes, so running many cells in one
  process would leak worker processes; letting the child exit reaps them.

Usage
-----
    python scripts/sensitivity_ga.py --list
    python scripts/sensitivity_ga.py --num-tasks 8 --task-index 0

Shards are deterministic: cell *i* belongs to shard ``i % num_tasks``, so all
shards can run concurrently as separate PBS jobs and their CSVs concatenated.
"""

import argparse
import csv
import multiprocessing
import os
import pickle
import queue as queue_module
import sys
import time
import traceback
from contextlib import redirect_stdout

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import src.genetic_algorithm.genetic as ga  # noqa: E402
import hyperopt_common as hc  # noqa: E402

# The published SGGA configuration -- the centre of the grid.
BASELINE = {"N": 90, "k": 10, "PCX": 0.1, "PMUT": 0.15, "steps": 100}

# One-at-a-time sweeps. The baseline value of each parameter is omitted here
# and contributed once by the single baseline condition.
SWEEPS = {
    "N": [30, 60, 150],
    "k": [5, 20],
    "PCX": [0.05, 0.3, 0.6],
    "PMUT": [0.05, 0.3, 0.5],
}

DEFAULT_SIZES = (20, 50, 100)
FIELDNAMES = [
    "condition", "param", "value", "is_baseline",
    "N", "k", "PCX", "PMUT", "steps",
    "graph_type", "file", "sim", "n",
    "S", "S_prime", "fixed_points", "wall_s", "seed", "status",
]


def conditions():
    """Every parameter setting to test, baseline first."""
    out = [{"condition": "baseline", "param": "-", "value": "-",
            "is_baseline": 1, **BASELINE}]
    for param, values in SWEEPS.items():
        for value in values:
            cfg = dict(BASELINE)
            cfg[param] = value
            out.append({"condition": f"{param}={value}", "param": param,
                        "value": value, "is_baseline": 0, **cfg})
    return out


def graphs(data_dir, sizes, per_file):
    """Graphs to evaluate on, as (graph_type, file, sim) triples.

    Deterministic: files come from hyperopt_common.get_all_files (sorted) and
    sims are the first `per_file` keys in pickle order.
    """
    out = []
    for path in hc.get_all_files(dir=data_dir):
        if not any(f"nNodes{size}" in os.path.basename(path) for size in sizes):
            continue
        with open(path, "rb") as f:
            data = pickle.load(f)
        graph_type = os.path.basename(os.path.dirname(path))
        for sim in list(data.keys())[:per_file]:
            out.append((graph_type, path, sim, len(data[sim])))
    return out


def _child(path, sim, seed, queue):
    """Run one SGGA restart and put (permutation, seconds) on the queue."""
    start = time.time()
    rng = np.random.default_rng(seed)
    # islands() is extremely chatty; the useful numbers come back as values.
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
        _, perm = ga.islands(path, sim, rng=rng)
    queue.put((np.asarray(perm, dtype=int), time.time() - start))


def run_cell(cfg, graph, seed):
    """Apply cfg to the genetic module globals and evaluate one graph."""
    graph_type, path, sim, n = graph
    for key in ("N", "k", "PCX", "PMUT", "steps"):
        setattr(ga, key, cfg[key])

    queue = multiprocessing.Queue()
    proc = multiprocessing.Process(target=_child, args=(path, sim, seed, queue))
    proc.start()

    # Poll rather than a bare queue.get(): a child that dies (islands() raising
    # inside its own pool, say) would otherwise leave the parent blocked
    # forever, and the whole shard would sit there burning walltime.
    result = None
    while result is None:
        try:
            result = queue.get(timeout=5)
        except queue_module.Empty:
            if not proc.is_alive():
                try:                      # anything it managed to put
                    result = queue.get_nowait()
                except queue_module.Empty:
                    break
    proc.join()
    if result is None:
        raise RuntimeError(f"SGGA child exited with code {proc.exitcode} "
                           f"without a result; see the job's stderr")
    perm, wall = result

    with open(path, "rb") as f:
        A = pickle.load(f)[sim]
    metrics = hc.symmetry_metrics(A, hc.perm_to_matrix(perm))

    return {
        **{key: cfg[key] for key in ("condition", "param", "value", "is_baseline",
                                     "N", "k", "PCX", "PMUT", "steps")},
        "graph_type": graph_type,
        "file": os.path.relpath(path, PROJECT_ROOT),
        "sim": sim,
        "n": n,
        "S": metrics["S"],
        "S_prime": metrics["S_prime"],
        "fixed_points": metrics["fixed_points"],
        "wall_s": round(wall, 2),
        "seed": seed,
        "status": "ok",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/test/")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES),
                        help="Node counts to include (default: 20 50 100)")
    parser.add_argument("--graphs-per-file", type=int, default=1,
                        help="Graphs taken from each pickle (default: 1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="runs/sensitivity_test")
    parser.add_argument("--num-tasks", type=int, default=1,
                        help="Split the cells into this many shards (PBS array jobs)")
    parser.add_argument("--task-index", type=int, default=0,
                        help="Which shard to run, 0-based")
    parser.add_argument("--list", action="store_true",
                        help="Print the cells this shard would run and exit")
    args = parser.parse_args()

    if not 0 <= args.task_index < args.num_tasks:
        parser.error(f"--task-index must be in [0, {args.num_tasks})")

    # Shard by graph, not by cell: every shard then runs the complete condition
    # sweep on its own graphs, so each output CSV supports the within-graph
    # comparison on its own and a lost shard costs graphs, not conditions.
    all_graphs = graphs(args.data_dir, args.sizes, args.graphs_per_file)
    my_graphs = [g for j, g in enumerate(all_graphs)
                 if j % args.num_tasks == args.task_index]
    cells = [(cfg, graph) for cfg in conditions() for graph in all_graphs]
    mine = [(i, cfg, graph) for i, (cfg, graph) in enumerate(cells)
            if graph in my_graphs]

    print(f"{len(cells)} cells over {len(all_graphs)} graphs; {len(mine)} cells "
          f"({len(my_graphs)} graphs) in shard {args.task_index}/{args.num_tasks}")
    if args.list:
        for i, cfg, graph in mine:
            print(f"  [{i}] {cfg['condition']:<12} n={graph[3]:<4} "
                  f"{os.path.basename(graph[1])} sim={graph[2]}")
        return

    os.makedirs(os.path.join(PROJECT_ROOT, args.out_dir), exist_ok=True)
    out_path = os.path.join(PROJECT_ROOT, args.out_dir,
                            f"ga_sensitivity_{args.task_index}of{args.num_tasks}.csv")

    # Written incrementally: a walltime kill then leaves usable partial results
    # instead of nothing.
    with open(out_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for i, cfg, graph in mine:
            label = f"[{i}] {cfg['condition']} n={graph[3]} sim={graph[2]}"
            print(f"==> {label}", flush=True)
            try:
                row = run_cell(cfg, graph, args.seed)
            except Exception as exc:
                traceback.print_exc()
                row = {name: "" for name in FIELDNAMES}
                row.update({key: cfg[key] for key in
                            ("condition", "param", "value", "is_baseline",
                             "N", "k", "PCX", "PMUT", "steps")})
                row.update({"graph_type": graph[0],
                            "file": os.path.relpath(graph[1], PROJECT_ROOT),
                            "sim": graph[2], "n": graph[3],
                            "seed": args.seed, "status": f"error: {exc}"})
            writer.writerow(row)
            handle.flush()
            print(f"    S'={row['S_prime']} wall={row['wall_s']}s", flush=True)

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
