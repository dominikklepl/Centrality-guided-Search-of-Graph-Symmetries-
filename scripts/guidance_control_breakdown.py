#!/usr/bin/env python3
"""Break a guidance-control run down by family, size, density and rewiring.

The pooled table hides two things. Most of the test set is ties -- the LRM
half-swap is found exactly by every arm, so those graphs contribute no
information about guidance and only dilute the pooled p-value. And the guidance
could plausibly help in one regime and hurt in another; a mean over all of them
would show nothing either way.

So: marginals first (each factor, pooling the others), then the full cells. The
`n_disc` column is the count of *discriminating* graphs -- those where the four
arms did not all return the same S' -- and every mean and test in that row is
computed on those only. A row with n_disc = 0 is a regime where the question
does not arise.

    python scripts/guidance_control_breakdown.py \
        results/guidance_control_tabu_centrality_test280.csv
"""
import argparse
import re

import numpy as np
import pandas as pd

CONTROLS = ("real", "shuffled", "uniform_fp", "uniform")
# The comparison that matters: guidance as published against the same code path
# with the guidance carrying nothing.
PAIRS = (("real", "uniform"), ("real", "shuffled"))

NAME = re.compile(r"^(?P<family>.+?)_nNodes(?P<n>\d+)_density(?P<density>\d+)"
                  r"(?:_rew(?P<rew>\d+))?:(?P<idx>\d+)$")


def wilcoxon(x, y):
    try:
        from scipy.stats import wilcoxon as w
    except Exception:
        return float("nan")
    if len(x) < 3 or not np.any(np.asarray(x) - np.asarray(y)):
        return float("nan")
    return float(w(x, y, zero_method="zsplit").pvalue)


def load(path):
    d = pd.read_csv(path)
    meta = d.graph.str.extract(NAME)
    if meta.family.isna().any():
        raise SystemExit("unparsed graph names: %s" %
                         d.graph[meta.family.isna()].head().tolist())
    d["family"] = meta.family
    d["density"] = meta.density.astype(int)
    # rew is an LRM-only factor; NA elsewhere, kept as -1 so it groups cleanly.
    d["rew"] = meta.rew.fillna(-1).astype(int)
    sp = d[[f"sprime_{c}" for c in CONTROLS]].values
    d["discriminating"] = sp.max(axis=1) - sp.min(axis=1) > 0
    return d


def summarise(label, g):
    disc = g[g.discriminating]
    row = {"group": label, "n": len(g), "n_disc": len(disc)}
    if not len(disc):
        return row
    for c in CONTROLS:
        row[c] = disc[f"sprime_{c}"].mean()
    for a, b in PAIRS:
        x, y = disc[f"sprime_{a}"].values, disc[f"sprime_{b}"].values
        d = y - x
        row[f"{a}v{b}_%"] = 100 * d.mean() / y.mean() if y.mean() else 0.0
        row[f"{a}v{b}_W"] = "%d/%d" % ((d > 0).sum(), (d < 0).sum())
        row[f"{a}v{b}_p"] = wilcoxon(x, y)
    row["F_real"] = disc.fp_real.mean()
    row["F_unif"] = disc.fp_uniform.mean()
    return row


def show(title, rows):
    t = pd.DataFrame(rows)
    if t.n_disc.sum() == 0:
        print(f"\n{title}\n  no discriminating graphs")
        return
    print(f"\n{title}")
    fmt = {c: "{:.5f}".format for c in CONTROLS}
    fmt.update({k: "{:+.2f}".format for k in t.columns if k.endswith("_%")})
    fmt.update({k: "{:.3g}".format for k in t.columns if k.endswith("_p")})
    fmt.update({k: "{:.2f}".format for k in ("F_real", "F_unif") if k in t})
    print(t.to_string(index=False, na_rep="-", formatters=fmt))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv")
    args = ap.parse_args()
    d = load(args.csv)

    print("%d graphs, %d discriminating (the rest return an identical S' in all "
          "four arms)" % (len(d), d.discriminating.sum()))
    print("gap%% is positive when `real` is better; W is real-wins/real-losses; "
          "means are over discriminating graphs only")

    for factor in ("family", "n", "density"):
        show(f"by {factor}", [summarise(f"{factor}={v}", g)
                              for v, g in d.groupby(factor)])

    lrm = d[d.rew >= 0]
    if len(lrm):
        show("by rewiring (LRM only)", [summarise(f"rew={v}", g)
                                        for v, g in lrm.groupby("rew")])

    show("cells", [summarise("%s n=%d d=%d%s" % (
        f, n, dens, "" if rw < 0 else " rew%d" % rw), g)
        for (f, n, dens, rw), g in d.groupby(["family", "n", "density", "rew"])])


if __name__ == "__main__":
    main()
