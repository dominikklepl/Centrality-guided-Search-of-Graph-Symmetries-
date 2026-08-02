#!/usr/bin/env python3
"""TS against SGTS on the training graphs, per graph, S' and F side by side.

The two searches selected different budgets -- TS 4112 iterations, SGTS 6915 --
so a bare TS-vs-SGTS comparison confounds guidance with 68% more compute. TS is
therefore run at both its own budget and at SGTS's, and only the matched-budget
pair licenses a statement about guidance.

The quantity of interest is not only S'. `bias_sweep.py` showed that switching
the guidance off drives three training graphs to F >= n/2 while the mean S'
barely moves, so the two arms can score alike and arrive there by different
routes. F is reported per graph for that reason, alongside the raw D, which is
the numerator both scores share and the only one of the three that a fixed
point cannot flatter.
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

from src.tabu.tabu import robust_tabu  # noqa: E402
from src.tabu.tabu_centrality import guided_tabu  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402

import hyperopt_common as hc  # noqa: E402

# hyperparameters/tabu_hyperopt/best_params.pkl
TS = dict(iterations=4112,
          tenure_lo_ratio=0.4042796387653538,
          tenure_span=0.02802553320329702)
# hyperparameters/tabu_centrality_hyperopt/best_params.pkl
SGTS = dict(iterations=6915,
            tenure_lo_ratio=0.3413930044451836,
            tenure_span=0.019746989850742764,
            beta=0.5679659758533081,
            candidate_fraction=1.0,
            guidance_mode="bias",
            bias_strength=0.01624049137140033,
            centrality_type="all")
RUNS = 4
MAX_FIXED_POINTS = None

# TS at SGTS's budget isolates guidance from compute; TS at its own budget is
# what the paper would report. Both are needed to say which is which.
ARMS = {
    "TS": (TS, None),
    "TS@6915": ({**TS, "iterations": SGTS["iterations"]}, None),
    "SGTS": (SGTS, "guided"),
}


def evaluate(A, arm, seed, metric):
    """One graph, one arm -- the unit of work handed to a worker."""
    params, kind = ARMS[arm]
    common = dict(
        iterations=int(params["iterations"]),
        tenure_lo=params["tenure_lo_ratio"],
        tenure_hi=params["tenure_lo_ratio"] + params["tenure_span"],
        runs=RUNS,
        seed=seed,
        fp=MAX_FIXED_POINTS,
        patience=None,
    )
    if kind == "guided":
        best_state, _ = guided_tabu(
            A,
            centrality_type=params["centrality_type"],
            beta=params["beta"],
            candidate_fraction=params["candidate_fraction"],
            guidance_mode=params["guidance_mode"],
            bias_strength=params["bias_strength"],
            weights=None,
            **common,
        )
    else:
        best_state, _ = robust_tabu(A, **common)

    n = A.shape[0]
    m = hc.symmetry_metrics(A, hc.perm_to_matrix(best_state, n))
    return m["S_prime"], m["S"], m["D"], m["fixed_points"], n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/training/")
    ap.add_argument("--metric", default="sprime")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default="results/ts_vs_sgts.csv")
    args = ap.parse_args()

    graphs = hc.load_graphs(dir=args.data_dir)
    workers = args.workers or available_cores()
    print(f"graphs {len(graphs)} | arms {args.arms} | seeds {args.seeds} "
          f"| workers {workers}")

    rows = []
    for arm in args.arms:
        for seed in args.seeds:
            t0 = time.time()
            res = hc.map_graphs(evaluate, [(A, arm, seed, args.metric)
                                           for A in graphs], workers)
            for i, (sp, s, d, f, n) in enumerate(res):
                rows.append(dict(arm=arm, seed=seed, graph=i, n=n,
                                 sprime=sp, s=s, D=d, F=f))
            sp = np.array([r[0] for r in res])
            fs = np.array([r[3] for r in res])
            print(f"  {arm:8s} seed={seed}  S'={sp.mean():.5f}  "
                  f"meanF={fs.mean():.1f}  maxF={fs.max()}  "
                  f"collapsed={(fs >= np.array([r[4] for r in res]) / 2).sum()}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    print("\n=== per arm, averaged over seeds and graphs ===")
    df["collapsed"] = df["F"] >= df["n"] / 2
    print(df.groupby("arm").agg(sprime=("sprime", "mean"),
                                S=("s", "mean"),
                                D=("D", "mean"),
                                meanF=("F", "mean"),
                                maxF=("F", "max"),
                                collapsed=("collapsed", "sum")
                                ).to_string(float_format=lambda x: f"{x:.5f}"))

    print("\n=== by graph size ===")
    print(df.groupby(["arm", "n"]).agg(sprime=("sprime", "mean"),
                                       meanF=("F", "mean"),
                                       maxF=("F", "max")
                                       ).to_string(float_format=lambda x: f"{x:.5f}"))

    # Paired over (graph, seed), which is the comparison the design supports:
    # every arm sees the identical graph under the identical seed.
    from scipy.stats import wilcoxon
    print("\n=== paired over (graph, seed) ===")
    piv = df.pivot_table(index=["graph", "seed"], columns="arm",
                         values=["sprime", "F"])
    for a, b in (("TS", "SGTS"), ("TS@6915", "SGTS")):
        if a not in piv["sprime"] or b not in piv["sprime"]:
            continue
        for q in ("sprime", "F"):
            x, y = piv[q][a], piv[q][b]
            diff = y - x
            if (diff == 0).all():
                print(f"  {q:6s} {b} vs {a}: identical on every pair")
                continue
            stat, p = wilcoxon(x, y)
            print(f"  {q:6s} {b} vs {a}: mean diff {diff.mean():+.5f}  "
                  f"{b} better on {(diff < 0).sum()}/{len(diff)}  p={p:.3g}")


if __name__ == "__main__":
    main()
