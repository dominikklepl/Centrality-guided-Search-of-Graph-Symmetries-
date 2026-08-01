#!/usr/bin/env python3
"""Does centrality guidance help? One paired test per plain/guided pair.

Reads the per-run permutation CSVs directly rather than going through
`collect_results.py`, so it can be run while a test-set job is still writing.
Each graph contributes its best S' over the recorded runs, which is the
statistic the manuscript reports, and the comparison is paired on the graph:
the same instance under the plain and the guided arm.
"""

import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PAIRS = [
    ("annealing", "annealing_centrality", "SA / SGSA"),
    ("ga", "ga_cg", "GA / SGGA"),
    ("tabu", "tabu_centrality", "TS / SGTS"),
    ("pso", "pso_centrality", "PSO / SGPSO"),
    ("de", "de_centrality", "DE / SGDE"),
    ("aco", "aco_centrality", "ACO / SGACO"),
]


def best_sprime(tree, algorithm):
    """{(graph_type, stem): best S' over the recorded runs}."""
    out = {}
    base = os.path.join(ROOT, tree, algorithm)
    if not os.path.isdir(base):
        return out
    for graph_type in sorted(os.listdir(base)):
        pdir = os.path.join(base, graph_type, "Permutations")
        if not os.path.isdir(pdir):
            continue
        for fname in os.listdir(pdir):
            if not fname.endswith(".csv"):
                continue
            try:
                df = pd.read_csv(os.path.join(pdir, fname))
            except Exception:
                continue
            if "Value" not in df or "Fixed_Points" not in df:
                continue
            n = sum(c.startswith("Node_") for c in df.columns)
            if n < 2:
                continue
            pairs = n * (n - 1)
            f = df["Fixed_Points"].to_numpy(float)
            # Value is the raw S; S' renormalises by the fixed-point-free pairs.
            sprime = df["Value"].to_numpy(float) * pairs / (pairs - f * (f - 1))
            # Strip the algorithm prefix so the two arms share a key.
            stem = fname[:-4].split("_permutations_", 1)[-1]
            out[(graph_type, stem)] = float(np.min(sprime))
    return out


def main():
    tree = sys.argv[1] if len(sys.argv) > 1 else "solutions_v2"
    rows = []
    for plain, guided, label in PAIRS:
        a, b = best_sprime(tree, plain), best_sprime(tree, guided)
        keys = sorted(set(a) & set(b))
        if len(keys) < 10:
            print(f"{label:14s} skipped -- {len(keys)} matched graphs "
                  f"(plain {len(a)}, guided {len(b)})")
            continue
        pa = np.array([a[k] for k in keys])
        pb = np.array([b[k] for k in keys])
        d = pb - pa                      # negative => guidance is better
        stat, p = wilcoxon(pa, pb)
        rows.append({
            "pair": label, "n_graphs": len(keys),
            "plain": pa.mean(), "guided": pb.mean(),
            "delta": d.mean(),
            "rel_%": 100 * d.mean() / pa.mean(),
            "guided_wins_%": 100 * (d < 0).mean(),
            "ties_%": 100 * (d == 0).mean(),
            "p": p,
        })

    if not rows:
        print("nothing matched")
        return
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    # The same question split by n, because the guidance term was found to be
    # ~10x louder at n=20 than at n=100 in the GA fitness.
    print("\nguided wins (%) by graph size")
    for plain, guided, label in PAIRS:
        a, b = best_sprime(tree, plain), best_sprime(tree, guided)
        keys = sorted(set(a) & set(b))
        if len(keys) < 10:
            continue
        by_n = defaultdict(list)
        for k in keys:
            stem = k[1]
            n = int(stem.split("nNodes")[1].split("_")[0])
            by_n[n].append(b[k] - a[k])
        cells = "  ".join(
            f"n={n}: {100 * np.mean(np.array(v) < 0):5.1f}% ({len(v)})"
            for n, v in sorted(by_n.items()))
        print(f"  {label:14s} {cells}")


if __name__ == "__main__":
    main()
