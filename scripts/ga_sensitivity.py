#!/usr/bin/env python3
"""Sensitivity sweep over the SGGA guided-fitness weight.

GA and SGGA are far too slow to admit a hyperparameter search -- a 500-trial
Optuna run costs roughly 200 days for GA and 5 years for SGGA at the measured
per-graph times -- so this sweep stands in for it. It varies the one knob that
the V2 analysis identified as load-bearing, ``SYM_GA_GUIDANCE_WEIGHT`` (the
hardcoded ``10`` on the centrality term of ``Fitness.evaluate``), and leaves
everything else at the published values.

Why that knob. The submitted fitness reads

    - mdiff / n*(n-1)/2 - 10*same_vertices

with no parentheses around the pair count, so the mismatch term is
``(mdiff/n)(n-1)/2 ~ mdiff/2`` and grows like n^2, while ``same_vertices`` is
O(1). Measured over random permutations the centrality term is 17.2% of the
objective at n=20, 4.5% at n=50 and 1.8% at n=100 -- guidance is an order of
magnitude louder on the smallest graphs, which is exactly where unguided GA
beats every guided method in the V1 results. Sweeping the weight down from 10
reproduces the large-n guidance share at small n and tests that explanation
directly.

Output is one JSON object per (block, variant, weight, file, graph, restart) on
its own line. Reruns skip keys already present in the output file, so a job that
hits its walltime can simply be resubmitted.

Nothing here writes to ``solutions/``: the sweep is a side experiment and must
not contaminate the reported results.
"""

import argparse
import contextlib
import io
import json
import os
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

TEST_ROOT = os.path.join(PROJECT_ROOT, "data", "test")


def _ba_er(size, count):
    return [
        (os.path.join(TEST_ROOT, fam, f"{fam}_nNodes{size}_density{dens}.p"), count)
        for fam in ("BA", "ER")
        for dens in (15, 40)
    ]


def _lrm(size, rewirings, count):
    return [
        (
            os.path.join(
                TEST_ROOT,
                "LRM_ER_rewired",
                f"LRM_ER_nNodes{size}_density{dens}_rew{rew}.p",
            ),
            count,
        )
        for dens in (15, 40)
        for rew in rewirings
    ]


# (file, graphs-to-take) per block. Counts are per file and always take the
# first k graph indices, so every arm sees exactly the same graphs.
#
# b3_rew0 and b4 carry more graphs than the rest because their outcome is
# binary -- LRM rew0 is exactly symmetric, and the quantity of interest is the
# fraction of graphs on which the method recovers the symmetry (SGGA: 100%,
# unguided GA: 29% at n=50 and 1.3% at n=100). Resolving a shift in a
# proportion needs a larger sample than resolving a shift in a mean, and those
# graphs are also the cheapest in the sweep because the search exits as soon as
# it hits zero mismatch.
BLOCKS = {
    "b1": _ba_er(20, 12),
    "b2": _ba_er(50, 8),
    "b3": _lrm(50, (1, 2, 3), 8) + _lrm(50, (0,), 20),
    "b4": _lrm(100, (0,), 20),
}


def s_scores(A, permutation):
    """Raw S and fixed-point-normalised S' for one permutation."""
    n = A.shape[0]
    P = np.zeros((n, n))
    P[np.arange(n), permutation] = 1
    residual = np.linalg.norm(A - P @ A @ P.T, ord="fro") ** 2
    fixed = int(sum(i == p for i, p in enumerate(permutation)))
    denom = n * (n - 1) - fixed * (fixed - 1)
    return residual / (n * (n - 1)), residual / denom, fixed


def run_one(task):
    """One restart of one graph. Runs in a worker process."""
    graph_file, graph_idx, restart, seed, variant = task
    try:
        if variant == "sgga":
            from src.genetic_algorithm.genetic import islands
        else:
            from src.genetic_algorithm.genetic_nocg import islands

        start = time.time()
        # islands() prints the whole population every generation.
        with contextlib.redirect_stdout(io.StringIO()):
            _, permutation = islands(graph_file, graph_idx, np.random.default_rng(seed))
        elapsed = time.time() - start

        with open(graph_file, "rb") as fh:
            A = pickle.load(fh)[graph_idx]
        s, sprime, fixed = s_scores(A, permutation)

        return {
            "file": os.path.basename(graph_file),
            "graph": graph_idx,
            "restart": restart,
            "seed": seed,
            "variant": variant,
            "s": s,
            "sprime": sprime,
            "fixed_points": fixed,
            "exact": bool(s == 0.0),
            "seconds": elapsed,
            "permutation": [int(x) for x in permutation],
        }
    except Exception as exc:  # a dead restart must not kill the sweep
        traceback.print_exc()
        return {
            "file": os.path.basename(graph_file),
            "graph": graph_idx,
            "restart": restart,
            "seed": seed,
            "variant": variant,
            "error": repr(exc),
        }


def key_of(record):
    return (record["file"], record["graph"], record["restart"], record["variant"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", required=True, choices=sorted(BLOCKS))
    parser.add_argument(
        "--weight",
        type=float,
        default=10.0,
        help="SYM_GA_GUIDANCE_WEIGHT for this arm (published value: 10)",
    )
    parser.add_argument("--variant", choices=("sgga", "ga"), default="sgga")
    parser.add_argument("--restarts", type=int, default=3)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="concurrent restarts; each holds an island pool of k=10 workers, "
        "so this is cores/10, not cores",
    )
    args = parser.parse_args()

    # Must precede the first import of src.genetic_algorithm.fitness, which
    # reads the knob once at module import. Workers inherit it either through
    # fork (already-imported module) or through the environment (spawn).
    os.environ["SYM_GA_GUIDANCE_WEIGHT"] = repr(args.weight)
    os.environ["SYM_GA_MISMATCH_NORM"] = "published"

    from src.utils.cluster import available_cores
    from src.genetic_algorithm.genetic import k as num_islands

    workers = args.workers or max(1, available_cores() // num_islands)

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    if "error" not in record:
                        done.add(key_of(record))
        print(f"resuming: {len(done)} restarts already recorded in {args.out}")

    tasks = []
    for graph_file, count in BLOCKS[args.block]:
        with open(graph_file, "rb") as fh:
            available = len(pickle.load(fh))
        if count > available:
            raise SystemExit(f"{graph_file} has {available} graphs, block wants {count}")
        for graph_idx in range(count):
            for restart in range(args.restarts):
                # Seed depends on the graph and restart but NOT on the weight,
                # so arms are paired: arm-to-arm differences are the knob, not
                # a different draw of initial populations.
                seed = 42 + 1000 * graph_idx + restart
                task = (graph_file, graph_idx, restart, seed, args.variant)
                if (os.path.basename(graph_file), graph_idx, restart, args.variant) in done:
                    continue
                tasks.append(task)

    print(
        f"block={args.block} variant={args.variant} weight={args.weight} "
        f"restarts={args.restarts} workers={workers} pending={len(tasks)}"
    )
    if not tasks:
        print("nothing to do")
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    completed = 0
    with open(args.out, "a", buffering=1) as sink, ProcessPoolExecutor(
        max_workers=workers
    ) as pool:
        futures = [pool.submit(run_one, task) for task in tasks]
        for future in as_completed(futures):
            record = future.result()
            record["weight"] = args.weight
            record["block"] = args.block
            sink.write(json.dumps(record) + "\n")
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                print(f"  {completed}/{len(tasks)} restarts done", flush=True)

    print("done")


if __name__ == "__main__":
    main()
