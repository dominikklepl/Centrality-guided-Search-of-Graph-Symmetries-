#!/usr/bin/env python3
"""Pilot: does taboo search improve the permutations BASIN already produced?

The cheapest possible test of the memetic composition. Every BASIN restart is
already stored -- `solutions_v2/basin/*/Permutations/*.csv` holds all five
permutations per graph, not just the best -- so the descent does not have to be
re-run. Each stored permutation is fed to `robust_tabu` as its starting state
and rescored.

This answers the question the tuning run would answer much more slowly: is
BASIN's output a good enough starting point that refining it beats taboo search
started cold? Cold taboo search is read from `solutions_v2/tabu`, so the
comparison is against the same runs already reported, at the same tuned
refinement budget.

Deliberately post-hoc and read-only. It writes one CSV and touches nothing in
the solution trees.

    python scripts/pilot_basin_ts.py --out results/pilot_basin_ts.csv
"""

import argparse
import glob
import multiprocessing
import os
import pickle
import re
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.basin.memetic import refine, score_perm  # noqa: E402
from src.utils.experiment_utils import hyperparams_path  # noqa: E402

NAME_RE = re.compile(r"^(?P<alg>.+?)_permutations_(?P<stem>.+)_sim(?P<idx>\d+)\.csv$")


def parse_csv(path, algorithm):
    """(stem, graph index, [(perm, stored S, stored F), ...]) from one file."""
    mo = NAME_RE.match(os.path.basename(path))
    if not mo or mo.group("alg") != algorithm:
        return None
    arr = np.atleast_2d(np.genfromtxt(path, delimiter=",", skip_header=1))
    rows = [(row[3:].astype(int), float(row[1]), int(row[2])) for row in arr]
    return mo.group("stem"), int(mo.group("idx")), rows


def load_graph(data_dir, gtype, stem, idx):
    with open(os.path.join(data_dir, gtype, f"{stem}.p"), "rb") as fh:
        return np.asarray(pickle.load(fh)[idx])


def work(job):
    """Refine every stored BASIN restart of one graph, under both fp regimes.

    Both regimes start from the *same* BASIN permutations, so the difference
    between the two refined columns is the cost of banning fixed points and
    nothing else. `fp0` is the regime the hybrid would actually ship in: BASIN
    reaches mean F = 0.68 unaided, and permissive taboo search drifts to F = 15,
    which is not a like-for-like refinement of what BASIN produced.
    """
    (path, gtype, data_dir, tabu_params, iterations, seed) = job
    parsed = parse_csv(path, "basin")
    if parsed is None:
        return None
    stem, idx, rows = parsed
    try:
        A = load_graph(data_dir, gtype, stem, idx)
    except (FileNotFoundError, KeyError, IndexError):
        return None
    n = A.shape[0]

    tenure_lo = tabu_params["tenure_lo_ratio"]
    tenure_hi = tenure_lo + tabu_params["tenure_span"]
    regimes = {"free": tabu_params.get("max_fixed_points"), "fp0": 0}

    before, fp_before = [], []
    after = {k: [] for k in regimes}
    fp_after = {k: [] for k in regimes}
    rejected = {k: 0 for k in regimes}
    for r, (perm, _, _) in enumerate(rows):
        if sorted(perm.tolist()) != list(range(n)):
            return None
        _, sp0, f0 = score_perm(A, perm)
        before.append(sp0)
        fp_before.append(f0)
        for label, fp in regimes.items():
            # A start with F > fp is infeasible, and `_feasible_start` silently
            # swaps in a random derangement -- i.e. that restart is not warm
            # started at all. Under fp0 that applies to every BASIN restart with
            # a fixed point, so it is counted rather than left to be assumed
            # away.
            if fp is not None and f0 > fp:
                rejected[label] += 1
            out = refine(A, perm, iterations=iterations, tenure_lo=tenure_lo,
                         tenure_hi=tenure_hi, seed=seed + r, fp=fp)
            _, sp1, f1 = score_perm(A, out)
            after[label].append(sp1)
            fp_after[label].append(f1)

    b = int(np.argmin(before))
    out = {
        "graph_type": gtype,
        "stem": stem,
        "index": idx,
        "n": n,
        "basin_sprime": before[b],
        "basin_fp": fp_before[b],
        "restarts": len(rows),
    }
    for label in regimes:
        a = int(np.argmin(after[label]))
        out[f"refined_{label}_sprime"] = after[label][a]
        out[f"refined_{label}_fp"] = fp_after[label][a]
        out[f"cold_{label}"] = rejected[label]
    return out


def best_sprime_from(root, algorithm, data_dir):
    """Best-of-restarts S' per graph for an already-scored method."""
    out = {}
    for path in glob.glob(f"{root}/{algorithm}/*/Permutations/*.csv"):
        gtype = path.split(os.sep)[-3]
        parsed = parse_csv(path, algorithm)
        if parsed is None:
            continue
        stem, idx, rows = parsed
        n = int(re.search(r"nNodes(\d+)", stem).group(1))
        full = n * (n - 1)
        sp = [s * full / (full - f * (f - 1)) for _, s, f in rows]
        out[(gtype, stem, idx)] = min(sp)
    return out


def _match(df, lookup):
    return [lookup.get((r.graph_type, r.stem, r.index), np.nan) for r in df.itertuples()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solutions", default=os.environ.get("SOLUTIONS_DIR", "solutions_v2"))
    p.add_argument("--data-dir", default="data/test/")
    p.add_argument("--iterations", type=int, default=None,
                   help="refinement budget (default: the tuned tabu budget)")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, help="Only the first N result files (smoke test)")
    p.add_argument("--out", default="results/pilot_basin_ts.csv")
    args = p.parse_args()

    with open(hyperparams_path("tabu"), "rb") as fh:
        tabu_params = pickle.load(fh)
    iterations = args.iterations or int(tabu_params["iterations"])

    workers = args.workers
    if workers <= 0:
        from src.utils.cluster import available_cores

        workers = available_cores(reserve=1)

    root = os.path.join(PROJECT_ROOT, args.solutions)
    data_dir = os.path.join(PROJECT_ROOT, args.data_dir)
    paths = sorted(glob.glob(f"{root}/basin/*/Permutations/*.csv"))
    if args.limit:
        paths = paths[: args.limit]
    print(f"{len(paths)} BASIN result files under {root}")
    print(f"refinement budget {iterations}, {workers} workers")

    jobs = [(path, path.split(os.sep)[-3], data_dir, tabu_params, iterations,
             args.seed) for path in paths]

    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(processes=workers) as pool:
        rows = [r for r in pool.imap_unordered(work, jobs, chunksize=1) if r]

    import pandas as pd

    df = pd.DataFrame(rows)
    # The two cold-start columns: permissive taboo search from solutions_v2, and
    # the fixed-point-banned arm from solutions_v2_fp0. The latter is the one the
    # hybrid has to beat, since it is the only comparison at BASIN's own F.
    df["ts_sprime"] = _match(df, best_sprime_from(root, "tabu", data_dir))
    fp0_root = root + "_fp0"
    df["ts_fp0_sprime"] = (_match(df, best_sprime_from(fp0_root, "tabu", data_dir))
                           if os.path.isdir(fp0_root) else np.nan)

    os.makedirs(os.path.dirname(os.path.join(PROJECT_ROOT, args.out)), exist_ok=True)
    df.to_csv(os.path.join(PROJECT_ROOT, args.out), index=False)
    print(f"\nwrote {args.out} ({len(df)} graphs)\n")

    sp = ["basin_sprime", "refined_free_sprime", "refined_fp0_sprime",
          "ts_sprime", "ts_fp0_sprime"]
    print("mean S'")
    print(df[sp].mean().round(5).to_string())
    print("\nmean S' by size")
    print(df.groupby("n")[sp].mean().round(5).to_string())

    print("\nwin rates")
    for col in ("refined_free_sprime", "refined_fp0_sprime"):
        for ref in ("basin_sprime", "ts_sprime", "ts_fp0_sprime"):
            m = df.dropna(subset=[ref])
            if not len(m):
                continue
            print(f"  {col:20s} beats {ref:15s} "
                  f"{(m[col] < m[ref] - 1e-12).mean():.3f}  ({len(m)} graphs)")

    print("\nmean fixed points")
    print(df[["basin_fp", "refined_free_fp", "refined_fp0_fp"]].mean().round(3).to_string())
    tot = df.restarts.sum()
    print(f"\nrestarts whose warm start was infeasible and fell back to a random\n"
          f"derangement: free {df.cold_free.sum()}/{tot}, "
          f"fp0 {df.cold_fp0.sum()}/{tot}")


if __name__ == "__main__":
    main()
