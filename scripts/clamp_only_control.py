#!/usr/bin/env python3
"""Run the clamp-only SGSA control over the test set.

Companion to ``src/annealing/sa_centrality_clamponly.py``. The corrected SGSA
changes three things at once (acceptance on S', a hard fixed-point guard, and
the identity barred) and is retuned on top of that, so a straight V1-vs-V2
comparison cannot say which change moved the numbers. This control runs the
submitted implementation, with the submitted hyperparameters, changed in
exactly one way: the identity permutation is excluded, so runs cannot be
poisoned by the nan cascade at F = n.

The comparison ladder for the response letter is then

    published V1   ->  clamp-only  ->  corrected + retuned
                       (defect 3)     (defects 1 and 2, new parameters)

Seeds, restart count and step budget match ``run_annealing_centrality.py``
exactly, so rows line up one-to-one with the published SGSA results and with
the V2 run.

Output is a single tidy CSV rather than a solutions/ tree: this is evidence for
the response letter, not a method of the paper, and nothing downstream should
be able to pick it up by accident.

    python scripts/clamp_only_control.py --out runs/control/clamp_only.csv
"""

import argparse
import csv
import os
import pickle
import sys
import time
import traceback
from multiprocessing import Pool

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.annealing.sa_centrality_clamponly import annealing  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402
from src.utils.experiment_utils import get_all_test_files  # noqa: E402

# Deliberately the V1 search, not the S'-tuned one: the question this control
# answers is what the submitted configuration would have produced.
V1_PARAMS_PATH = os.path.join(
    PROJECT_ROOT, "hyperparameters", "sa_centrality_hyperopt", "best_params.pkl"
)

FIELDS = [
    "graph_type",
    "file",
    "graph_idx",
    "run",
    "n",
    "D",
    "S",
    "S_prime",
    "fixed_points",
    "seconds",
]


def score(A, perm):
    """Raw and fixed-point-normalised score for one permutation."""
    n = A.shape[0]
    P = np.zeros((n, n))
    P[np.arange(n), perm] = 1
    D = float(np.linalg.norm(A - P @ A @ P.T, ord="fro") ** 2)
    F = int(np.sum(np.diag(P)))
    denom = n * (n - 1) - F * (F - 1)
    return {
        "n": n,
        "D": D,
        "S": D / (n * (n - 1)),
        # The clamp guarantees F <= n-2, hence denom >= 4n-6 > 0. A non-positive
        # denominator here would mean the clamp failed, so do not paper over it.
        "S_prime": D / denom,
        "fixed_points": F,
    }


def process_graph(task):
    """One graph, ``restarts`` independent runs. Returns a list of rows."""
    graph_file, graph_idx, steps, restarts, seed, params = task
    graph_type = os.path.basename(os.path.dirname(graph_file))
    try:
        with open(graph_file, "rb") as fh:
            A = pickle.load(fh)[graph_idx]

        rows = []
        for i in range(restarts):
            np.random.seed(seed + i)
            started = time.time()
            perm, _ = annealing(
                A,
                steps=steps,
                temp=params["temp"],
                division_constant=params["division_constant"],
                probability_constant=params["probability_constant"],
                centrality_type="all",
            )
            elapsed = time.time() - started
            row = {
                "graph_type": graph_type,
                "file": os.path.relpath(graph_file, PROJECT_ROOT),
                "graph_idx": graph_idx,
                "run": i,
                "seconds": elapsed,
            }
            row.update(score(A, perm))
            rows.append(row)
        print(
            f"{graph_type} {os.path.basename(graph_file)} [{graph_idx}] "
            f"best S'={min(r['S_prime'] for r in rows):.4f}",
            flush=True,
        )
        return rows
    except Exception:  # noqa: BLE001 - one bad graph must not kill the sweep
        print(f"FAILED {graph_file} [{graph_idx}]", flush=True)
        traceback.print_exc()
        return []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--restarts", type=int, default=5)
    p.add_argument("--graph-type", default=None)
    p.add_argument("--out", default="runs/control/clamp_only.csv")
    p.add_argument("--no-parallel", action="store_true")
    args = p.parse_args()

    with open(V1_PARAMS_PATH, "rb") as fh:
        params = pickle.load(fh)
    print(f"V1 hyperparameters: {params}")

    all_files = get_all_test_files(args.graph_type)
    tasks = []
    for graph_type, files in sorted(all_files.items()):
        for graph_file in sorted(files):
            with open(graph_file, "rb") as fh:
                n_graphs = len(pickle.load(fh))
            for idx in range(n_graphs):
                # Same seed as run_annealing_centrality.py, so this control and
                # the V2 run start from the same permutations.
                tasks.append(
                    (graph_file, idx, args.steps, args.restarts, 42 + idx, params)
                )

    cores = 1 if args.no_parallel else available_cores(reserve=1)
    print(f"{len(tasks)} graphs x {args.restarts} restarts on {cores} cores")

    out_path = os.path.join(PROJECT_ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        if cores > 1:
            with Pool(processes=cores) as pool:
                for rows in pool.imap_unordered(process_graph, tasks):
                    writer.writerows(rows)
                    fh.flush()
        else:
            for task in tasks:
                writer.writerows(process_graph(task))
                fh.flush()

    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
