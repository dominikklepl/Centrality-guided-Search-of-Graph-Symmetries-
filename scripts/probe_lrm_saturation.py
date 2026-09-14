"""Does the rewired LRM stay trivially solvable as n grows?

On the V2 test set (n = 50, 100) tabu matches or beats the constructive
half-swap bound on 1599 of 1600 LRM graphs, and reaches S' = 0 on every single
rew0 graph. That is a ceiling: the family cannot discriminate between methods
that all hit the optimum. Before designing a harder family it is worth knowing
whether the ceiling is a property of the *sizes* we test at or of the LRM
construction itself.

This runs the tuned plain arm on unrewired LRM at larger n and reports, per
cell, how often it recovers the planted half-swap (S' = 0). If S' = 0 survives
to n = 1000, growing n buys no difficulty and the fix has to be structural.

    python scripts/probe_lrm_saturation.py --sizes 200 500
    python scripts/probe_lrm_saturation.py --sizes 1000 --runs 1 --graphs 3
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.tabu.tabu import robust_tabu  # noqa: E402
from src.utils.objective import max_fixed_points  # noqa: E402


def sprime_of(A, perm):
    """S' of an explicit permutation, the paper's fixed-point-normalised score."""
    n = A.shape[0]
    B = A[np.ix_(perm, perm)]
    D = float(((A - B) ** 2).sum())
    F = int((perm == np.arange(n)).sum())
    return D / (n * (n - 1) - F * (F - 1))


def half_swap(n):
    """The planted automorphism of every LRM: sigma(i) = i + n/2, mod n."""
    return np.roll(np.arange(n), n // 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/probe_lrm")
    ap.add_argument("--sizes", type=int, nargs="+", default=[200, 500])
    ap.add_argument("--densities", type=int, nargs="+", default=[15, 40])
    ap.add_argument("--graphs", type=int, default=10, help="graphs per cell")
    ap.add_argument("--runs", type=int, default=5, help="restarts per graph")
    ap.add_argument("--iterations", type=int, default=None,
                    help="override the tuned budget. The neighbourhood is O(n^2), "
                         "so the tuned 30000 iterations bought at n=100 is ~4x "
                         "fewer sweeps at n=200; pass 'n^2-scaled' budgets here to "
                         "separate genuine difficulty from under-budgeting.")
    ap.add_argument("--scale-iterations", action="store_true",
                    help="set iterations to tuned * (n/100)^2, per cell")
    args = ap.parse_args()

    with open(os.path.join(PROJECT_ROOT, "hyperparameters/tabu_hyperopt/best_params.pkl"), "rb") as f:
        p = pickle.load(f)
    lo = p["tenure_lo_ratio"]
    print("tuned tabu params: iterations=%d tenure=[%.4f, %.4f]"
          % (p["iterations"], lo, lo + p["tenure_span"]))
    print()
    print("%5s %4s %7s %9s %11s %11s %9s %7s  %s"
          % ("n", "dens", "graphs", "iters", "S'_planted", "S'_tabu_med", "%S'=0",
             "s/graph", "verdict"))

    for n in args.sizes:
        iterations = args.iterations or p["iterations"]
        if args.scale_iterations:
            iterations = int(p["iterations"] * (n / 100.0) ** 2)
        for d in args.densities:
            path = os.path.join(
                PROJECT_ROOT, args.data_dir, "LRM_ER_rewired",
                # `--densities` here are percents, matching the filenames the
                # generator writes (`density15`); the generator's own flag takes
                # fractions. Passing 15 to *that* flag clips p to 1.0 and makes
                # each LRM half complete -- every node interchangeable, all four
                # centralities identical, and the probe silently meaningless.
                "LRM_ER_nNodes%d_density%d_rew0.p" % (n, d),
            )
            if not os.path.exists(path):
                print("%5d %4d   missing %s" % (n, d, path))
                continue
            with open(path, "rb") as f:
                graphs = pickle.load(f)

            keys = sorted(graphs)[: args.graphs]
            planted, found, times = [], [], []
            for k in keys:
                A = np.asarray(graphs[k], dtype=float)
                planted.append(sprime_of(A, half_swap(A.shape[0])))
                t0 = time.time()
                _, s = robust_tabu(
                    A,
                    iterations=iterations,
                    tenure_lo=lo,
                    tenure_hi=lo + p["tenure_span"],
                    runs=args.runs,
                    fp=max_fixed_points(A.shape[0]),
                    seed=p["seed"],
                    patience=p["patience"],
                )
                times.append(time.time() - t0)
                found.append(s)

            found = np.array(found)
            frac0 = float((found < 1e-12).mean())
            verdict = "SATURATED" if frac0 == 1.0 else (
                "partial" if frac0 > 0 else "HARD")
            print("%5d %4d %7d %9d %11.2e %11.3e %8.0f%% %7.1f  %s"
                  % (n, d, len(keys), iterations, max(planted),
                     float(np.median(found)), 100 * frac0,
                     float(np.median(times)), verdict))


if __name__ == "__main__":
    main()
