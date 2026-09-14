"""Rebuild the per-cell timing CSV of a cell that was solved but never collected.

Not needed for the tables: `scripts/collect_results.py` now
enumerates cells from `Permutations/` and rebuilds any missing timing row in
memory (reusing `HEADER`, `SIM_RE` and `cell_rows` from here), so an uncollected
cell can no longer go missing from `combined_results.csv`. This script remains
the way to materialise the repair *on disk* -- for anything that reads the
timing CSVs directly -- and is where the reconstruction logic lives.

`scripts/audit_solutions.py` finds the cells: a runner collects from the
`file_results` of *that invocation*, so a resumed job never writes the two
per-cell artifacts for a cell whose graphs an earlier job had already solved.
`scripts/collect_results.py` takes its rows from the timing CSV and merges S'
onto them, so such a cell is absent from `combined_results.csv` entirely -- not
merely missing a timing column.

Everything that file carries except the clock is recoverable from
`Permutations/{method}_permutations_{stem}_sim{index}.csv`, which stores one row
per restart with `Run, Value, Fixed_Points, Node_*`:

    Min/Median/Max_Value        order statistics of the restarts' raw S
    *_Fixed_Points              the fixed-point count of those same restarts
    Restarts                    the row count

The three time columns and `Iterations` are written empty and are NaN
downstream, and every reconstructed row carries `Timing_Reconstructed = 1`, so a
table that reports execution time can exclude them explicitly rather than
averaging over a silently smaller sample. That flag is the reason this is a
repair and not a forgery: the S' numbers are exactly the ones the runner
produced, and no time is invented.

A timing file that is merely *short* is the same defect one collection earlier
-- the invocation that wrote it held only its own graphs in `file_results` -- so
those cells are filled rather than skipped: the measured rows are kept verbatim
with `Timing_Reconstructed = 0` and only the missing `Graph_Index` values are
reconstructed. So a repaired cell can be split honestly when time is reported.

The combined `{method}_{stem}.p` is *not* rebuilt -- nothing reads it (every
consumer walks `Permutations/`), and it would be a second copy of data already
on disk.

    python scripts/repair_timing.py --solutions-dir solutions_v2 --dry-run
    python scripts/repair_timing.py --solutions-dir solutions_v2 --go
"""

import argparse
import os
import pickle
import re
import sys

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

SIM_RE = re.compile(r"_sim(\d+)\.csv$")

HEADER = [
    "Graph_Index", "Total_Time", "Solution_Time", "Time_Per_Iteration",
    "Min_Value", "Median_Value", "Max_Value",
    "Iterations", "Min_Fixed_Points", "Median_Fixed_Points", "Max_Fixed_Points",
    "Restarts", "Timing_Reconstructed",
]


def cells(test_dir):
    """`{(graph_type, stem): n_graphs}` for every graph pickle in the tree."""
    out = {}
    for graph_type in sorted(os.listdir(test_dir)):
        d = os.path.join(test_dir, graph_type)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name.endswith(".p"):
                with open(os.path.join(d, name), "rb") as f:
                    out[(graph_type, name[:-2])] = len(pickle.load(f))
    return out


def cell_rows(perm_dir, method, stem):
    """One timing row per graph, read back from that graph's restart file.

    Ordering is on raw S, matching what the runner wrote: the fixed-point count
    reported beside a value is the count of the restart that produced it, never
    an independent order statistic. collect_results.py recomputes the S' order
    separately, so the two rankings stay each other's check.
    """
    rows, index = [], 0
    while True:
        path = os.path.join(perm_dir, f"{method}_permutations_{stem}_sim{index}.csv")
        if not os.path.exists(path):
            break
        runs = pd.read_csv(path)
        if not {"Value", "Fixed_Points"}.issubset(runs.columns):
            return None, index
        runs = runs.sort_values("Value", kind="stable").reset_index(drop=True)
        mid = (len(runs) - 1) // 2
        rows.append([
            index, "", "", "",
            runs.loc[0, "Value"], runs.loc[mid, "Value"], runs.loc[len(runs) - 1, "Value"],
            "",
            runs.loc[0, "Fixed_Points"], runs.loc[mid, "Fixed_Points"],
            runs.loc[len(runs) - 1, "Fixed_Points"],
            len(runs), 1,
        ])
        index += 1
    return rows, index


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solutions-dir", default=os.environ.get("SOLUTIONS_DIR", "solutions_v2"))
    ap.add_argument("--test-dir", default=os.environ.get("SYM_TEST_DIR", "data/test"))
    ap.add_argument("--method", action="append",
                    help="restrict to these methods (repeatable); default all")
    ap.add_argument("--go", action="store_true", help="write the files (default: dry run)")
    args = ap.parse_args()

    expected = cells(args.test_dir)
    written = skipped = 0
    for method in sorted(os.listdir(args.solutions_dir)):
        mdir = os.path.join(args.solutions_dir, method)
        if not os.path.isdir(mdir) or (args.method and method not in args.method):
            continue
        for (graph_type, stem), n in sorted(expected.items()):
            gdir = os.path.join(mdir, graph_type)
            perm_dir = os.path.join(gdir, "Permutations")
            timing = os.path.join(gdir, f"{method}_time_{stem}.csv")
            if not os.path.isdir(perm_dir):
                continue
            # A timing file that is *shorter* than the solved set is the same
            # defect one collection earlier: the invocation that wrote it had
            # only its own graphs in `file_results`. Keep its measured rows --
            # they are the only real clock this cell will ever have -- and fill
            # the gaps, so `Timing_Reconstructed` splits the cell honestly.
            have = set()
            if os.path.exists(timing):
                try:
                    have = set(pd.read_csv(timing)["Graph_Index"].astype(int))
                except Exception:
                    print(f"  unreadable timing file {timing}, skipped")
                    skipped += 1
                    continue
            rows, solved = cell_rows(perm_dir, method, stem)
            if rows is not None and have:
                rows = [r for r in rows if r[0] not in have]
                if not rows:
                    continue
            if rows is None:
                print(f"  unparseable restart file in {method}/{graph_type}/{stem}, skipped")
                skipped += 1
                continue
            if not rows:
                continue
            print(f"{'write' if args.go else 'would write'} {timing}  "
                  f"{solved}/{n} graphs"
                  + (f"  (+{len(rows)} onto {len(have)} measured)" if have else ""))
            if args.go:
                new = pd.DataFrame(rows, columns=HEADER)
                if have:
                    old = pd.read_csv(timing)
                    # The rows this cell was actually timed on. Anything the
                    # runner wrote predates the flag, so it is measured by
                    # definition.
                    old["Timing_Reconstructed"] = 0
                    new = pd.concat([old, new], ignore_index=True)
                    new = new.reindex(columns=HEADER)
                new = new.sort_values("Graph_Index").reset_index(drop=True)
                new.to_csv(timing, index=False)
            written += 1

    print(f"\n{written} timing file(s) {'written' if args.go else 'to write'}, "
          f"{skipped} skipped")
    if not args.go and written:
        print("Re-run with --go to write them.")


if __name__ == "__main__":
    main()
