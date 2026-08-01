#!/usr/bin/env python3
"""Is a sweep's improvement real, or is it just collecting fixed points?

S' divides by `n(n-1) - F(F-1)`, so it already charges for a fixed point rather
than rewarding one: at equal D, a permutation with more fixed points scores
*worse*. That is the argument, and it is a static one -- it says nothing about
whether a longer run reaches its lower S' by matching more structure or by
letting F drift up while D falls faster than the shrinking denominator can
punish. The two are told apart by reading S beside S':

    S  = D / (n(n-1))                 no credit for fixed points
    S' = D / (n(n-1) - F(F-1))        the reported metric

Both are recoverable from what the sweeps already wrote, since
D = S' * (n(n-1) - F(F-1)), so this needs no reruns. If S falls with S', the run
is genuinely matching more of the graph. If S stalls or rises while S' falls, the
improvement is bookkeeping and the permutation is drifting toward the identity.

`max F` is printed for the same reason a mean is not enough: one graph collapsing
onto a near-identity is invisible in a mean over sixty.

    python scripts/sweep_report.py [results/*_sweep*.csv]
"""

import csv
import glob
import os
import sys

import numpy as np


def load(path):
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            n = int(r["n"])
            F = int(r["fixed_points"])
            sp = float(r["sprime"])
            D = sp * (n * (n - 1) - F * (F - 1))
            rows.append({
                "n": n,
                "level": int(r["patience"]) if "patience" in r else int(r["max_iter"]),
                "sprime": sp,
                "s": D / (n * (n - 1)),
                "F": F,
                "seconds": float(r["seconds"]),
            })
    return rows


def report(path):
    rows = load(path)
    if not rows:
        return
    print(f"\n=== {os.path.basename(path)}")
    print(f"{'level':>8} {'n':>5} {'median S+':>11} {'median S':>11} "
          f"{'mean F':>7} {'max F':>6} {'median s':>9}   {'dS+':>10} {'dS':>10}")
    prev = {}
    for lvl in sorted({r["level"] for r in rows}):
        for n in sorted({r["n"] for r in rows}):
            sel = [r for r in rows if r["level"] == lvl and r["n"] == n]
            if not sel:
                continue
            msp = float(np.median([r["sprime"] for r in sel]))
            ms = float(np.median([r["s"] for r in sel]))
            mf = float(np.mean([r["F"] for r in sel]))
            xf = max(r["F"] for r in sel)
            mt = float(np.median([r["seconds"] for r in sel]))
            d = ("", "") if n not in prev else (
                f"{msp - prev[n][0]:+10.5f}", f"{ms - prev[n][1]:+10.5f}")
            prev[n] = (msp, ms)
            print(f"{lvl:>8} {n:>5} {msp:>11.5f} {ms:>11.5f} {mf:>7.1f} "
                  f"{xf:>6} {mt:>9.2f}   {d[0]:>10} {d[1]:>10}")
        print()


def main():
    paths = sys.argv[1:] or sorted(glob.glob("results/*_sweep*.csv"))
    for p in paths:
        report(p)


if __name__ == "__main__":
    main()
