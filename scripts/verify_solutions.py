#!/usr/bin/env python3
"""Corpus-level audit of a solution tree: does every stored row check out?

The per-graph CSVs are the only thing standing between the searches and the
reported table, and `scripts/collect_results.py` trusts them completely -- it
rebuilds S' from the stored `Value` and `Fixed_Points` without ever looking at
the permutation beside them. A method whose runner recorded the wrong value, a
permutation that is not a permutation, or a fixed-point count that disagrees
with the permutation would all pass silently and inflate that method's numbers.

For every row of every `*_sim*.csv` under a solution tree this checks:

* the `Node_*` columns are a permutation of 0..n-1;
* `Fixed_Points` equals its actual number of fixed points;
* `Value` equals S = ||A - P A P^T||_F^2 / (n(n-1)) recomputed from it;
* the S' denominator n(n-1) - F(F-1) is strictly positive, i.e. F <= n-2.

    python scripts/verify_solutions.py --solutions solutions_v2
    python scripts/verify_solutions.py --solutions solutions_v2 --method tabu
"""

import argparse
import glob
import os
import pickle
import re
import sys
from collections import defaultdict

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

NAME_RE = re.compile(r"^(?P<alg>.+?)_permutations_(?P<stem>.+)_sim(?P<idx>\d+)\.csv$")


def raw_score(A, perm):
    n = A.shape[0]
    return float(np.sum((A - A[np.ix_(perm, perm)]) ** 2)) / (n * (n - 1))


def check_file(path, data_dir, tol):
    """(n_rows, [problem strings]) for one permutation CSV."""
    mo = NAME_RE.match(os.path.basename(path))
    if mo is None:
        return 0, [f"{path}: unparseable filename"]
    alg, stem, idx = mo.group("alg"), mo.group("stem"), int(mo.group("idx"))
    gtype = path.split(os.sep)[-3]

    try:
        with open(os.path.join(data_dir, gtype, f"{stem}.p"), "rb") as fh:
            A = np.asarray(pickle.load(fh)[idx])
    except (FileNotFoundError, KeyError, IndexError) as exc:
        return 0, [f"{path}: graph not found ({exc})"]

    arr = np.atleast_2d(np.genfromtxt(path, delimiter=",", skip_header=1))
    if arr.size == 0:
        return 0, [f"{path}: no rows"]
    n = A.shape[0]
    if arr.shape[1] != n + 3:
        return 0, [f"{path}: {arr.shape[1] - 3} node columns, graph has {n}"]

    bad = []
    for row in arr:
        run = int(row[0])
        value, fp = float(row[1]), int(row[2])
        perm = row[3:].astype(int).tolist()
        where = f"{alg}/{gtype}/{stem}[{idx}] run {run}"

        if sorted(perm) != list(range(n)):
            bad.append(f"{where}: not a permutation")
            continue
        true_fp = sum(i == v for i, v in enumerate(perm))
        if true_fp != fp:
            bad.append(f"{where}: Fixed_Points {fp}, permutation has {true_fp}")
        if n * (n - 1) - true_fp * (true_fp - 1) <= 0:
            bad.append(f"{where}: degenerate S' denominator, F={true_fp} of n={n}")
        true_value = raw_score(A, perm)
        if abs(true_value - value) > tol * max(1.0, abs(true_value)):
            bad.append(f"{where}: Value {value:.8g}, recomputed {true_value:.8g}")
    return len(arr), bad


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solutions", default=os.environ.get("SOLUTIONS_DIR", "solutions_v2"))
    p.add_argument("--data-dir", default="data/test/")
    p.add_argument("--method", action="append",
                   help="Only these methods (repeatable); default all")
    p.add_argument("--tol", type=float, default=1e-9)
    p.add_argument("--max-report", type=int, default=20)
    args = p.parse_args()

    root = os.path.join(PROJECT_ROOT, args.solutions)
    data_dir = os.path.join(PROJECT_ROOT, args.data_dir)
    methods = args.method or sorted(
        d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))

    total_bad = 0
    for method in methods:
        paths = sorted(glob.glob(f"{root}/{method}/*/Permutations/*.csv"))
        rows, bad = 0, []
        for path in paths:
            r, b = check_file(path, data_dir, args.tol)
            rows += r
            bad.extend(b)
        total_bad += len(bad)
        status = "OK" if not bad else f"{len(bad)} PROBLEMS"
        print(f"{method:20s} {len(paths):5d} files {rows:6d} rows  {status}")
        for line in bad[: args.max_report]:
            print(f"    {line}")
        if len(bad) > args.max_report:
            print(f"    ... and {len(bad) - args.max_report} more")

    print(f"\n{'all clean' if not total_bad else str(total_bad) + ' problems'}")
    return 1 if total_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
