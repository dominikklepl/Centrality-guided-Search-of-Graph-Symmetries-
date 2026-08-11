"""Find cells a resumed run solved but never collected.

Every runner collects its per-cell artifacts -- the combined `{base}.p` and the
`{algo}_time_{base}.csv` -- from `file_results`, which holds only the graphs
processed in *that invocation*. A run that resumes after a walltime kill skips
already-solved graphs by design, so a cell whose graphs were all solved by an
earlier job is never collected: the per-restart CSVs under `Permutations/` are
complete, the two per-cell files are absent, and nothing says so. Measured on
BASIN's six ER cells, 2026-08-10 -- 600 of 600 permutation CSVs present, no
timing at all.

`scripts/collect_results.py` reads the permutation CSVs, so S' is unaffected;
the loss is the timing column, which cannot be reconstructed after the fact
(the permutation CSV stores `Run, Value, Fixed_Points` and no clock). The cure
is to delete the cell's `Permutations/` and re-run it, which is why this script
reports rather than repairs -- deleting verified solutions is the caller's
decision, and the seeds are deterministic (`42 + idx`) so the re-run reproduces
them exactly.

    python scripts/audit_solutions.py                       # SOLUTIONS_DIR, all methods
    python scripts/audit_solutions.py --solutions-dir solutions_real_v2 \
        --test-dir data/real/graphs
"""

import argparse
import os
import pickle
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

SIM_RE = re.compile(r"_sim(\d+)\.csv$")


def cells(test_dir):
    """`{(graph_type, stem): n_graphs}` for every graph pickle in the tree."""
    out = {}
    for graph_type in sorted(os.listdir(test_dir)):
        d = os.path.join(test_dir, graph_type)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if not name.endswith(".p"):
                continue
            with open(os.path.join(d, name), "rb") as f:
                data = pickle.load(f)
            out[(graph_type, name[:-2])] = len(data)
    return out


def audit(solutions_dir, test_dir):
    expected = cells(test_dir)
    rows = []
    for algo in sorted(os.listdir(solutions_dir)):
        adir = os.path.join(solutions_dir, algo)
        if not os.path.isdir(adir):
            continue
        for (graph_type, stem), n in expected.items():
            gdir = os.path.join(adir, graph_type)
            perm_dir = os.path.join(gdir, "Permutations")
            if not os.path.isdir(perm_dir):
                continue
            prefix = f"{algo}_permutations_{stem}_sim"
            solved = sum(1 for f in os.listdir(perm_dir)
                         if f.startswith(prefix) and SIM_RE.search(f))
            if solved == 0:
                continue
            combined = os.path.join(gdir, f"{algo}_{stem}.p")
            timing = os.path.join(gdir, f"{algo}_time_{stem}.csv")
            missing = [label for label, path in
                       (("combined", combined), ("timing", timing))
                       if not os.path.exists(path)]
            if missing or solved < n:
                rows.append((algo, graph_type, stem, solved, n, missing))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solutions-dir",
                    default=os.environ.get("SOLUTIONS_DIR", "solutions"))
    ap.add_argument("--test-dir",
                    default=os.environ.get("SYM_TEST_DIR", "data/test"))
    args = ap.parse_args()

    rows = audit(args.solutions_dir, args.test_dir)
    if not rows:
        print(f"{args.solutions_dir}: every started cell is complete and collected.")
        return 0

    # Incomplete cells are ordinary in-progress work; uncollected ones are the
    # defect this script exists for, so they are counted separately.
    uncollected = [r for r in rows if r[5] and r[3] == r[4]]
    print(f"{'method':22s} {'type':16s} {'cell':44s} solved/total  missing")
    for algo, graph_type, stem, solved, n, missing in rows:
        print(f"{algo:22s} {graph_type:16s} {stem:44s} {solved:5d}/{n:<5d} "
              f"{','.join(missing) or '-'}")
    if uncollected:
        print(f"\n{len(uncollected)} cell(s) fully solved but not collected. "
              f"To repair one, delete its solutions and re-run that cell only --\n"
              f"  rm -r {args.solutions_dir}/<method>/<type>\n"
              f"  python run_<method>.py --graph-type <type>\n"
              f"Seeds are 42 + graph_index, so the re-run reproduces the "
              f"permutations byte for byte and restores the timing.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
