"""Check that every stored solution really is a permutation, and that its
recorded score is the score of that permutation.

Two independent things can go wrong in a solutions tree and neither shows up in
the aggregated table:

1. The stored row is not a permutation at all -- a repeated or out-of-range
   image, or the wrong number of columns for the graph size. A relaxation-based
   method that fails to round cleanly would produce exactly this.
2. The row is a valid permutation but the `Value` beside it is not its score,
   because the runner scored one thing and wrote another.

(1) is checked on every run of every graph; it costs nothing. (2) needs the
adjacency matrix, so it is checked on a stride-sampled subset (`--recheck`),
recomputing S = ||A - PAP^T||_F^2 / (n(n-1)) and F = tr(P) from the stored
permutation and comparing against the stored `Value` and `Fixed_Points`.

    python scripts/validate_permutations.py --solutions-dir solutions_v2
    python scripts/validate_permutations.py --solutions-dir solutions_v2 --recheck 20
"""
import argparse
import glob
import os
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
STEM = re.compile(r"^(?P<method>.+?)_permutations_(?P<stem>.+)_sim(?P<idx>\d+)\.csv$")


def graph_path(family, stem):
    return ROOT / "data" / "test" / family / f"{stem}.p"


def check_file(path, recheck_every=0, cache=None):
    """Return (n_runs, list of problem strings) for one permutation file."""
    base = os.path.basename(path)
    m = STEM.match(base)
    if not m:
        return 0, [f"{path}: unparseable filename"]
    stem, idx = m.group("stem"), int(m.group("idx"))
    family = os.path.basename(os.path.dirname(os.path.dirname(path)))

    d = pd.read_csv(path)
    node_cols = [c for c in d.columns if c.startswith("Node_")]
    n_expected = int(re.search(r"nNodes(\d+)", stem).group(1))
    bad = []
    if len(node_cols) != n_expected:
        bad.append("%s: %d Node_ columns, graph has %d nodes"
                   % (base, len(node_cols), n_expected))
        return len(d), bad

    P = d[["Node_%d" % i for i in range(n_expected)]].to_numpy()
    if not np.issubdtype(P.dtype, np.integer):
        if not np.all(P == np.round(P)):
            bad.append("%s: non-integer entries" % base)
            return len(d), bad
        P = P.astype(int)

    for r in range(P.shape[0]):
        row = P[r]
        if row.min() < 0 or row.max() >= n_expected:
            bad.append("%s run %d: entries outside [0, %d)" % (base, r, n_expected))
        elif len(np.unique(row)) != n_expected:
            dup = n_expected - len(np.unique(row))
            bad.append("%s run %d: %d repeated images" % (base, r, dup))

    # Stored fixed-point counts, checkable without the graph.
    if "Fixed_Points" in d.columns:
        fp = (P == np.arange(n_expected)).sum(axis=1)
        wrong = np.flatnonzero(fp != d["Fixed_Points"].to_numpy())
        for r in wrong[:3]:
            bad.append("%s run %d: Fixed_Points=%s, tr(P)=%d"
                       % (base, r, d["Fixed_Points"].iloc[r], fp[r]))

    if recheck_every and idx % recheck_every == 0 and not bad:
        gp = graph_path(family, stem)
        if gp.exists():
            if gp not in cache:
                cache.clear()  # one graph file at a time; these are 100-graph pickles
                with open(gp, "rb") as fh:
                    cache[gp] = pickle.load(fh)
            # The runners index the pickle by integer key (`pickle.load(f)[idx]`
            # in every run_*.py), so sim{idx} is that key, not a position.
            A = np.asarray(cache[gp][idx], dtype=float)
            full = n_expected * (n_expected - 1)
            for r in range(P.shape[0]):
                perm = P[r]
                B = A[np.ix_(perm, perm)]
                s = float(((A - B) ** 2).sum()) / full
                stored = float(d["Value"].iloc[r])
                if abs(s - stored) > 1e-9 * max(1.0, abs(stored)):
                    bad.append("%s run %d: Value=%.12g, recomputed S=%.12g"
                               % (base, r, stored, s))

    return len(d), bad


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--solutions-dir", default="solutions_v2")
    ap.add_argument("--recheck", type=int, default=0,
                    help="recompute S from the permutation for every Nth graph "
                         "index (0 = never)")
    args = ap.parse_args()

    root = ROOT / args.solutions_dir
    methods = sorted(p.name for p in root.iterdir() if p.is_dir())
    cache = {}
    for method in methods:
        files = sorted(glob.glob(str(root / method / "*" / "Permutations" / "*.csv")))
        runs = 0
        problems = []
        for f in files:
            k, bad = check_file(f, args.recheck, cache)
            runs += k
            problems.extend(bad)
        print("%-22s %5d files %7d runs  %s"
              % (method, len(files), runs,
                 "OK" if not problems else "%d PROBLEMS" % len(problems)))
        for p in problems[:20]:
            print("    " + p)
        if len(problems) > 20:
            print("    ... %d more" % (len(problems) - 20))


if __name__ == "__main__":
    main()
