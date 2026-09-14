#!/usr/bin/env python
"""Aggregate the BASIN component-ablation shards into one table.

`scripts/basin_ablation.py` writes one CSV per shard, appending as it goes, so a
resumed shard extends its own file. Two shard families coexist -- the 16-way
split of the first batch and the 4-way split of the second -- and they are
disjoint by construction. That is asserted rather than assumed: a stale shard
left over from an earlier split would double-count its cells and shift every
median it touches, silently.

Coverage is asserted per arm against the reference arm's grid (44 cells x 100
graphs). A gap is printed and raises unless --allow-gaps, because averaging over
a partial arm reports a different corpus for that row than for the reference.

Writes results/basin_ablation_runs.csv (one row per arm x graph, the shard
columns plus the derived cell) and results/basin_ablation_summary.csv (one row
per arm x cell, each ablation arm paired against the reference on the same
graphs).
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = ["arm", "graph_file", "graph_index"]
PAIR = ["graph_file", "graph_index"]
CELL = ["family", "size", "density", "axis"]

# The stem carries the cell. `graph_type` is the directory name, which spells the
# two structured families with the generator's suffix; the tables use the family
# name, so strip it here and never re-parse a filename downstream.
_SUFFIXES = ("_rewired", "_swapped")
_RE_SIZE = re.compile(r"nNodes(\d+)")
_RE_DENSITY = re.compile(r"density(\d+)")
_RE_AXIS = re.compile(r"(?:rew|pert)(\d+)")


def derive_cell(df: pd.DataFrame) -> pd.DataFrame:
    stem = df["graph_file"].map(lambda p: os.path.basename(p).rsplit(".", 1)[0])
    family = df["graph_type"].astype(str)
    for suffix in _SUFFIXES:
        family = family.str.replace(suffix, "", regex=False)
    df = df.copy()
    df["family"] = family
    df["size"] = stem.str.extract(_RE_SIZE)[0].astype(int)
    df["density"] = stem.str.extract(_RE_DENSITY)[0].astype(int)
    # BA and ER have no difficulty axis; 0 is their single rung, not a missing value.
    df["axis"] = stem.str.extract(_RE_AXIS)[0].fillna("0").astype(int)
    return df


def load_shards(shard_dir: str) -> pd.DataFrame:
    paths = sorted(glob.glob(os.path.join(shard_dir, "basin_ablation_shard*.csv")))
    if not paths:
        sys.exit(f"no shard files under {shard_dir}")
    frames = []
    for path in paths:
        part = pd.read_csv(path)
        part["shard"] = os.path.basename(path)
        print(f"  {os.path.basename(path):<34} {len(part):>6} rows")
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)

    dup = df.duplicated(subset=KEY, keep=False)
    if dup.any():
        clashes = df.loc[dup, KEY + ["shard"]].sort_values(KEY)
        print(f"\n{int(dup.sum())} rows share an (arm, graph_file, graph_index) key:")
        print(clashes.head(10).to_string(index=False))
        sys.exit("duplicate keys: a stale shard from an earlier split is present")
    return df


def check_coverage(df: pd.DataFrame, reference_arm: str, allow_gaps: bool) -> None:
    if reference_arm not in set(df["arm"]):
        sys.exit(f"no rows for reference arm {reference_arm!r}")
    ref = df[df["arm"] == reference_arm]
    ref_graphs = set(map(tuple, ref[PAIR].itertuples(index=False, name=None)))
    print(f"\nreference arm covers {len(ref_graphs)} graphs "
          f"in {ref.groupby(CELL).ngroups} cells")

    print("\narm                    rows   cells   missing vs reference")
    incomplete = []
    for arm, part in df.groupby("arm", sort=True):
        graphs = set(map(tuple, part[PAIR].itertuples(index=False, name=None)))
        missing = len(ref_graphs - graphs)
        flag = "" if missing == 0 else f"  <-- {missing} missing"
        print(f"  {arm:<20} {len(part):>6} {part.groupby(CELL).ngroups:>7}"
              f"   {missing:>6}{flag}")
        if missing:
            incomplete.append(arm)
    if incomplete and not allow_gaps:
        sys.exit("\nincomplete arms: " + ", ".join(incomplete) +
                 " -- rerun their shards, or pass --allow-gaps to report as-is")


def summarise(df: pd.DataFrame, reference_arm: str) -> pd.DataFrame:
    """One row per arm x cell, paired against the reference on the same graphs.

    Medians, not means: S' is skewed and every downstream test is rank-based.
    `delta_median` is the median of the per-graph differences, which is not the
    difference of the medians and is the quantity the paired test reports.
    Direction is read off win/tie/loss, never off sign(delta) -- a cell can be
    majority-tie at delta 0 and still be strictly one-sided.
    """
    ref = (df[df["arm"] == reference_arm]
           .set_index(PAIR)[["S_prime"]]
           .rename(columns={"S_prime": "S_prime_ref"}))
    joined = df.join(ref, on=PAIR)
    joined["delta"] = joined["S_prime"] - joined["S_prime_ref"]

    rows = []
    for (arm, *cell), part in joined.groupby(["arm"] + CELL, sort=True):
        sprime = part["S_prime"]
        delta = part["delta"]
        rows.append({
            "arm": arm,
            "family": cell[0], "size": cell[1], "density": cell[2], "axis": cell[3],
            "n": len(part),
            "sprime_median": sprime.median(),
            "sprime_iqr": sprime.quantile(0.75) - sprime.quantile(0.25),
            "sprime_ref_median": part["S_prime_ref"].median(),
            "delta_median": delta.median(),
            "win": int((delta < 0).sum()),
            "tie": int((delta == 0).sum()),
            "loss": int((delta > 0).sum()),
            "fixed_points_median": part["fixed_points"].median(),
            "seconds_median": part["seconds"].median(),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard-dir", default=os.path.join(REPO, "results", "basin_ablation"))
    ap.add_argument("--runs-out", default=os.path.join(REPO, "results", "basin_ablation_runs.csv"))
    ap.add_argument("--summary-out", default=os.path.join(REPO, "results", "basin_ablation_summary.csv"))
    ap.add_argument("--reference-arm", default="reference")
    ap.add_argument("--allow-gaps", action="store_true",
                    help="report an incomplete arm instead of failing on it")
    args = ap.parse_args()

    print("reading shards")
    df = derive_cell(load_shards(args.shard_dir))
    print(f"\n{len(df)} unique rows across {df['arm'].nunique()} arms")

    check_coverage(df, args.reference_arm, args.allow_gaps)

    df.to_csv(args.runs_out, index=False)
    print(f"\nwrote {os.path.relpath(args.runs_out, REPO)} ({len(df)} rows)")

    summary = summarise(df, args.reference_arm)
    summary.to_csv(args.summary_out, index=False)
    print(f"wrote {os.path.relpath(args.summary_out, REPO)} ({len(summary)} rows)")

    print("\npooled median S' per arm "
          "(console diagnostic only -- families are never pooled in a reported table)")
    pooled = df.groupby("arm")["S_prime"].median().sort_values()
    ref_med = pooled[args.reference_arm]
    for arm, med in pooled.items():
        print(f"  {arm:<20} {med:.6f}  {(med - ref_med) / ref_med * 100:+7.2f}%")


if __name__ == "__main__":
    main()
