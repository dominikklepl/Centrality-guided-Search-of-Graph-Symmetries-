#!/usr/bin/env python3
"""Read `results/guidance_convergence.csv` and answer the path question.

Three blocks, in the order the question was asked:

1. **Faster?** Per family and configuration, the median `iters_to_target` --
   iterations to first reach the common target, the worst final score among that
   (graph, seed)'s configurations. Every arm clears that bar by construction, so
   this comparison is not decided by who finished lowest. `auc` and
   `iters_to_final` sit beside it; `final_sprime` is reported only so the reader
   can see the arms end within a percent or two of each other, which is the
   premise of asking about the path at all.

2. **Different path?** `diverge_iter` (first iteration whose state differs from
   the reference run), `path_dist_mean` (mean per-position disagreement over the
   subsampled walk) and `best_dist_to_ref` (distance between final best states).
   The two questions are separable and the split is the point: a configuration
   with `best_dist_to_ref == 0` walked a different route to the *same*
   permutation, which is a statement about the trajectory and not about quality.

3. **Is the short tenure guidance-enabled?** The 2x2 of guidance x tenure, per
   family, as medians and as the interaction contrast

       (plain@sgts - plain@ts) - (guided@sgts - guided@ts)

   on each measure. If the short SGTS tenure is something guidance *permits*,
   plain should be hurt more by moving to it than the guided arms are, i.e. the
   contrast is positive on a cost measure.

Tests are paired Wilcoxon over the matched (graph, seed) units against the
reference configuration, one test per family x configuration, BH-corrected
within each family and measure -- the same convention as the ablation tables.

    uv run python scripts/guidance_convergence_report.py
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

REFERENCE = ("plain", "-", "ts")
FAMILIES = ["BA", "ER", "LRM", "MMM"]
UNIT = ["graph", "graph_index", "seed"]

# The grouping key of every table. A family is not the unit of analysis here:
# LRM rew10 and rew30 are different problems (and rew0/pert0 are a solved one),
# so pooling them would report the composition of the graph list rather than a
# property of the method -- the same rule the ablation tables already follow.
GROUP = "cell"


def cell_of(graph: str) -> str:
    """`BA n100 d15`, `LRM n50 d40 rew30` -- family, size, density and the
    family's own difficulty rung, read off the filename.

    Size is part of the key because guidance strength scales with n (the reason
    n=50 is kept in the tuning grid), so pooling sizes would average an effect
    that is known to vary along one of the pooled axes."""
    stem = graph[:-2] if graph.endswith(".p") else graph
    parts = stem.split("_")
    fam = "LRM" if stem.startswith("LRM") else parts[0]
    size = next((p.replace("nNodes", "n") for p in parts if p.startswith("nNodes")), "n?")
    dens = next((p.replace("density", "d") for p in parts if p.startswith("density")), "?")
    rung = next((p for p in parts if p.startswith(("rew", "pert"))), None)
    return f"{fam} {size} {dens}" + (f" {rung}" if rung else "")


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg, NaN-safe: absent tests stay absent rather than
    shrinking the correction's denominator."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    idx = np.argsort(p[ok])
    ranked = p[ok][idx] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[idx] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out


def config_label(row) -> str:
    if row["arm"] == "plain":
        return f"plain@{row['tenure']}"
    return f"{row['arm']}/{row['centrality']}@{row['tenure']}"


def paired(df: pd.DataFrame, measure: str) -> pd.DataFrame:
    """One row per (family, config): median, median difference from the
    reference, win rate and a paired Wilcoxon over matched units."""
    rows = []
    for cell, fam in df.groupby(GROUP, observed=True):
        ref = fam[fam["config"] == "plain@ts"].set_index(UNIT)[measure]
        for cfg, sub in fam.groupby("config"):
            s = sub.set_index(UNIT)[measure]
            common = ref.index.intersection(s.index)
            a, b = s.loc[common].to_numpy(), ref.loc[common].to_numpy()
            d = a - b
            fin = np.isfinite(d)
            p = np.nan
            # All-ties is the honest answer on a measure where the arms agree
            # exactly, not an error: wilcoxon raises rather than returning 1.
            if fin.sum() >= 5 and np.any(d[fin] != 0):
                p = float(wilcoxon(a[fin], b[fin], zero_method="wilcox").pvalue)
            rows.append({
                GROUP: cell, "config": cfg, "n": int(fin.sum()),
                "median": float(np.nanmedian(a)),
                "delta_vs_ref": float(np.nanmedian(d[fin])) if fin.any() else np.nan,
                "better": float((d[fin] < 0).mean()) if fin.any() else np.nan,
                "tie": float((d[fin] == 0).mean()) if fin.any() else np.nan,
                "p": p,
            })
    out = pd.DataFrame(rows)
    out["p_bh"] = np.concatenate([bh(g["p"].to_numpy())
                                  for _, g in out.groupby(GROUP, sort=False, observed=True)])
    return out


def interaction(df: pd.DataFrame, measure: str) -> pd.DataFrame:
    """(plain@sgts - plain@ts) - (guided@sgts - guided@ts), per family.

    Positive means plain pays more for the short tenure than the guided arm
    does, which is the signature of a tenure that guidance enables.
    """
    rows = []
    for cell, fam in df.groupby(GROUP, observed=True):
        wide = fam.pivot_table(index=UNIT, columns="config", values=measure)
        if "plain@ts" not in wide or "plain@sgts" not in wide:
            continue
        plain = wide["plain@sgts"] - wide["plain@ts"]
        for cfg in [c for c in wide.columns if not c.startswith("plain")]:
            if not cfg.endswith("@sgts"):
                continue
            partner = cfg.replace("@sgts", "@ts")
            if partner not in wide:
                continue
            guided = wide[cfg] - wide[partner]
            contrast = (plain - guided).dropna()
            p = np.nan
            if len(contrast) >= 5 and np.any(contrast != 0):
                p = float(wilcoxon(contrast).pvalue)
            rows.append({
                GROUP: cell, "guided_arm": cfg.replace("@sgts", ""),
                "n": int(len(contrast)),
                "plain_cost_of_short": float(plain.median()),
                "guided_cost_of_short": float(guided.median()),
                "interaction": float(contrast.median()),
                "p": p,
            })
    out = pd.DataFrame(rows)
    if len(out):
        out["p_bh"] = bh(out["p"].to_numpy())
    return out


def show(title: str, frame: pd.DataFrame, floats: dict | None = None) -> None:
    print(f"\n=== {title} ===")
    if not len(frame):
        print("(empty)")
        return
    with pd.option_context("display.width", 200, "display.max_rows", 400,
                           "display.max_columns", 40):
        print(frame.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/guidance_convergence.csv")
    ap.add_argument("--out-prefix", default="results/guidance_convergence")
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(PROJECT_ROOT, args.csv))
    df["config"] = df.apply(config_label, axis=1)
    df["family"] = pd.Categorical(df["family"], FAMILIES, ordered=True)
    df[GROUP] = df["graph"].map(cell_of)
    # Sort the cell axis on the numbers inside the label, not on the label --
    # lexically `n100 < n20 < n50` and `pert16 < pert4`, which puts the size and
    # difficulty ladders in the wrong order in every table.
    def cell_key(c: str):
        fam, rest = c.split(" ", 1)
        nums = [int(x) for x in re.findall(r"\d+", rest)]
        return (FAMILIES.index(fam) if fam in FAMILIES else 99, *nums)

    order = sorted(df[GROUP].unique(), key=cell_key)
    df[GROUP] = pd.Categorical(df[GROUP], order, ordered=True)

    units = df.groupby(GROUP, observed=True)[UNIT].nunique().max(axis=1)
    print(f"{len(df)} rows, {df['config'].nunique()} configurations, "
          f"units per family:\n{units.to_string()}")

    # Block 1 -- speed. Cell medians first, so the tables below are read against
    # a picture of where each family sits.
    cells = (df.groupby([GROUP, "config"], observed=True)
               .agg(n=("final_sprime", "size"),
                    final=("final_sprime", "median"),
                    to_target=("iters_to_target", "median"),
                    to_final=("iters_to_final", "median"),
                    improvements=("n_improvements", "median"),
                    auc=("auc", "median"))
               .reset_index())
    show("cell medians", cells)

    for measure in ("iters_to_target", "auc", "iters_to_final", "final_sprime"):
        show(f"paired vs plain@ts -- {measure}", paired(df, measure))

    # Block 2 -- path. The reference row is dropped: its divergence from itself
    # is zero by construction and would read as a configuration that never left.
    path = (df[df["config"] != "plain@ts"]
            .groupby([GROUP, "config"], observed=True)
            .agg(diverge_iter=("diverge_iter", "median"),
                 path_dist=("path_dist_mean", "median"),
                 best_dist=("best_dist_to_ref", "median"),
                 same_answer=("best_dist_to_ref", lambda s: float((s == 0).mean())))
            .reset_index())
    show("path divergence from the deployed unguided run", path)

    # Block 3 -- the 2x2.
    for measure in ("iters_to_target", "auc", "final_sprime"):
        show(f"guidance x tenure interaction -- {measure}",
             interaction(df, measure))

    out = os.path.join(PROJECT_ROOT, args.out_prefix)
    cells.to_csv(f"{out}_cells.csv", index=False)
    path.to_csv(f"{out}_path.csv", index=False)
    paired(df, "iters_to_target").to_csv(f"{out}_paired.csv", index=False)
    print(f"\nwrote {out}_{{cells,path,paired}}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
