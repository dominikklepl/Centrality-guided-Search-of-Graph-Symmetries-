#!/usr/bin/env python3
"""Where, if anywhere, does TS guidance help? A stratified read of TS vs SGTS.

The pooled test says nothing (p = 0.056, 73% exact ties). That pooled null can
hide two very different situations: guidance that is inert everywhere, or
guidance that helps in one regime and hurts in another. This script splits the
same paired comparison by graph family, size, density and -- for LRM -- planted
rewiring level, and reports the magnitude of the wins and losses separately from
their frequency, because a 73% tie rate makes any win-rate alone misleading.
"""

import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEM = re.compile(r"nNodes(\d+)_density(\d+)(?:_rew(\d+))?")


def load(tree, algorithm):
    """{(graph_type, stem): (best S', all-run S' array, best fixed points)}."""
    out = {}
    base = os.path.join(ROOT, tree, algorithm)
    for graph_type in sorted(os.listdir(base)):
        pdir = os.path.join(base, graph_type, "Permutations")
        if not os.path.isdir(pdir):
            continue
        for fname in os.listdir(pdir):
            if not fname.endswith(".csv"):
                continue
            df = pd.read_csv(os.path.join(pdir, fname))
            n = sum(c.startswith("Node_") for c in df.columns)
            pairs = n * (n - 1)
            f = df["Fixed_Points"].to_numpy(float)
            sp = df["Value"].to_numpy(float) * pairs / (pairs - f * (f - 1))
            stem = fname[:-4].split("_permutations_", 1)[-1]
            out[(graph_type, stem)] = (float(np.min(sp)), sp,
                                       float(f[int(np.argmin(sp))]))
    return out


def strata(key):
    graph_type, stem = key
    m = STEM.search(stem)
    n, dens, rew = int(m.group(1)), int(m.group(2)), m.group(3)
    return graph_type, n, dens, (int(rew) if rew is not None else None)


def block(title, groups):
    """One table: frequency and magnitude of guidance's effect per stratum."""
    print(f"\n{title}")
    print(f"  {'stratum':22s} {'N':>5s} {'TS':>9s} {'SGTS':>9s} {'rel%':>7s} "
          f"{'win%':>6s} {'tie%':>6s} {'loss%':>6s} {'med|win|':>9s} "
          f"{'med|loss|':>9s} {'p':>9s}")
    for name, (a, b) in groups:
        a, b = np.array(a), np.array(b)
        d = b - a
        win, tie, loss = d < 0, d == 0, d > 0
        try:
            p = wilcoxon(a, b).pvalue if tie.sum() < len(d) else float("nan")
        except ValueError:
            p = float("nan")
        mw = np.median(np.abs(d[win])) if win.any() else float("nan")
        ml = np.median(np.abs(d[loss])) if loss.any() else float("nan")
        print(f"  {name:22s} {len(d):5d} {a.mean():9.5f} {b.mean():9.5f} "
              f"{100 * d.mean() / a.mean():7.2f} {100 * win.mean():6.1f} "
              f"{100 * tie.mean():6.1f} {100 * loss.mean():6.1f} "
              f"{mw:9.2e} {ml:9.2e} {p:9.2g}")


def main():
    tree = sys.argv[1] if len(sys.argv) > 1 else "solutions_v2"
    ts, sg = load(tree, "tabu"), load(tree, "tabu_centrality")
    keys = sorted(set(ts) & set(sg))
    print(f"{len(keys)} matched graphs in {tree}/")

    def collect(labeller):
        g = defaultdict(lambda: ([], []))
        for k in keys:
            lab = labeller(*strata(k))
            if lab is None:
                continue
            g[lab][0].append(ts[k][0])
            g[lab][1].append(sg[k][0])
        return sorted(g.items(), key=lambda kv: str(kv[0]))

    block("by graph family", collect(lambda t, n, d, r: t))
    block("by size", collect(lambda t, n, d, r: f"n={n}"))
    block("by density", collect(lambda t, n, d, r: f"d={d}%"))
    block("by family x size",
          collect(lambda t, n, d, r: f"{t[:12]} n={n}"))
    block("LRM by planted rewiring",
          collect(lambda t, n, d, r: f"rew{r}" if r is not None else None))

    # Are the ties the two arms agreeing on a good solution, or both stalling?
    # Compare the tied graphs' scores against the untied ones.
    tied = [k for k in keys if ts[k][0] == sg[k][0]]
    untied = [k for k in keys if ts[k][0] != sg[k][0]]
    print(f"\nties: {len(tied)}/{len(keys)}  "
          f"mean S' tied {np.mean([ts[k][0] for k in tied]):.5f}  "
          f"untied {np.mean([ts[k][0] for k in untied]):.5f}")
    # A tie on the best run does not mean the arms searched alike; check whether
    # the whole run distribution coincides, which would mean SGTS is inert.
    same_all = sum(np.allclose(np.sort(ts[k][1]), np.sort(sg[k][1]))
                   for k in tied)
    print(f"of those ties, {same_all} have identical scores on all runs "
          f"(guidance changed nothing at all)")

    # Fixed points: guidance could be trading S' against a different F regime.
    fa = np.array([ts[k][2] for k in keys])
    fb = np.array([sg[k][2] for k in keys])
    print(f"fixed points at the best run: TS {fa.mean():.2f}  "
          f"SGTS {fb.mean():.2f}")


if __name__ == "__main__":
    main()
