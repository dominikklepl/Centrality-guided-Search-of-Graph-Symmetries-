#!/usr/bin/env python3
"""Does SGTS's centrality bias do anything?

The 500-trial SGTS search selected ``guidance_mode="bias"`` with
``bias_strength=0.0162`` -- 1.6x the floor of the searched range, and every one
of the 23 trials scoring below 0.10 sits between 0.016 and 0.038, with TPE
pushing the sampled median from the log-uniform prior's ~0.17 down to 0.026.
That is the search turning the guidance off, the same outcome the previous
search reached through ``candidate_fraction=0.998``.

This holds the winning configuration fixed and moves ``bias_strength`` alone,
including 0.0 (guidance off, i.e. plain tabu on a guided arm's budget). Three
seeds per point, because a 1.9% difference is only a result if it is larger
than the seed-to-seed spread.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.tabu.tabu_centrality import guided_tabu  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402

import hyperopt_common as hc  # noqa: E402

# The SGTS winner, hyperparameters/tabu_centrality_hyperopt/best_params.pkl.
# bias_strength is the swept axis and so is absent here.
WINNER = dict(
    iterations=6915,
    tenure_lo_ratio=0.3413930044451836,
    tenure_span=0.019746989850742764,
    beta=0.5679659758533081,
    candidate_fraction=1.0,
    guidance_mode="bias",
    centrality_type="all",
)
# Matches the search: RUNS in scripts/hyperopt_tabu.py.
RUNS = 4
MAX_FIXED_POINTS = None

# 0.0 is the control. The rest spans the searched range, densely where the
# search converged and out to the 3.0 ceiling it never visited.
GRID = [0.0, 0.0162, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0]


def evaluate(A, bias_strength, seed, metric):
    """One graph, one bias strength -- the unit of work handed to a worker."""
    best_state, _ = guided_tabu(
        A,
        iterations=int(WINNER["iterations"]),
        tenure_lo=WINNER["tenure_lo_ratio"],
        tenure_hi=WINNER["tenure_lo_ratio"] + WINNER["tenure_span"],
        runs=RUNS,
        seed=seed,
        fp=MAX_FIXED_POINTS,
        patience=None,
        centrality_type=WINNER["centrality_type"],
        beta=WINNER["beta"],
        candidate_fraction=WINNER["candidate_fraction"],
        guidance_mode=WINNER["guidance_mode"],
        bias_strength=float(bias_strength),
        weights=None,
    )
    # Two scores per cell: the search objective, which applies the >n/2
    # rejection and is therefore comparable with the 0.09151 the study reports,
    # and the raw S', which cannot be inflated by a rejection and is what the
    # paper would print.
    n = A.shape[0]
    P = hc.perm_to_matrix(best_state, n)
    m = hc.symmetry_metrics(A, P)
    return (
        hc.objective_score(A, P, metric=metric),
        m["S_prime"],
        m["fixed_points"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/training/")
    ap.add_argument("--metric", default="sprime")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--grid", type=float, nargs="+", default=GRID)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default="results/bias_sweep.csv")
    args = ap.parse_args()

    graphs = hc.load_graphs(dir=args.data_dir)
    workers = args.workers or available_cores()
    print(f"graphs {len(graphs)} | grid {args.grid} | seeds {args.seeds} "
          f"| workers {workers}")

    rows = []
    for bias in args.grid:
        for seed in args.seeds:
            t0 = time.time()
            tasks = [(A, bias, seed, args.metric) for A in graphs]
            res = hc.map_graphs(evaluate, tasks, workers)
            obj = hc.aggregate([r[0] for r in res], graphs, "graph")
            sprime = float(np.mean([r[1] for r in res]))
            maxfp = int(max(r[2] for r in res))
            rejected = sum(1 for r in res if r[0] >= 1000.0)
            rows.append(dict(bias_strength=bias, seed=seed, objective=obj,
                             sprime=sprime, max_fp=maxfp, rejected=rejected,
                             seconds=time.time() - t0))
            print(f"  bias={bias:<7g} seed={seed}  objective={obj:.5f}  "
                  f"S'={sprime:.5f}  maxF={maxfp}  rejected={rejected}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    print("\n=== mean over seeds ===")
    g = df.groupby("bias_strength").agg(
        objective=("objective", "mean"),
        sprime_mean=("sprime", "mean"),
        sprime_sd=("sprime", "std"),
        max_fp=("max_fp", "max"),
    )
    print(g.to_string(float_format=lambda x: f"{x:.5f}"))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
