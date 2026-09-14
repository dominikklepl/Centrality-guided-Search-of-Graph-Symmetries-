"""Confirm the mask/bias split at enough graphs to act on, and price it.

`scripts/probe_guidance_mechanism.py` found, on 5 graphs and one cell, that
bias-mode guidance takes plain TS from 40% to 100% of modular-mirror graphs at or
below the planted bound, while every guided arm loses on BA and ER. Two things
follow that a 5-graph probe cannot settle, and both decide whether MMM belongs in
`data/training/` -- a change that invalidates all twelve V2 hyperparameter
searches, so it should not rest on 5 graphs:

1. Does the MMM effect hold across perturbation levels and densities, or is
   it one lucky cell? Reported as the paired median difference against plain TS
   on the same graphs, plus the win rate.
2. What does it cost on the families where guidance hurts? This is the
   number that decides whether one tuned `bias_strength` can serve all four
   families at once, or whether the guidance has to become instance-adaptive.
   A single scalar tuned on a mixture returns a composition-weighted compromise,
   so the cost side is not a footnote -- it is the constraint.

Everything is paired: every arm sees the same graphs, and the comparison is the
median of per-graph differences, never the difference of medians.

    python scripts/probe_guidance_sweep.py
    python scripts/probe_guidance_sweep.py --graphs 20 --workers 14
"""
import argparse
import itertools
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.data.modular_mirror import sample_modular_mirror  # noqa: E402
from src.tabu.tabu import robust_tabu  # noqa: E402
from src.tabu.tabu_centrality import guided_tabu  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402
from src.utils.objective import max_fixed_points  # noqa: E402

# (label, guidance_mode, candidate_fraction, bias_strength). `None` mode is the
# plain arm. The bias grid brackets the value the mechanism probe liked (0.5) on
# both sides, because the cost on BA/ER is what limits how large it can be.
ARMS = [
    ("plain", None, None, None),
    ("mask@0.25", "mask", 0.25, 0.0),
    ("bias@0.25", "bias", 1.0, 0.25),
    ("bias@0.5", "bias", 1.0, 0.5),
    ("bias@1.0", "bias", 1.0, 1.0),
]


def sprime_of(A, perm):
    n = A.shape[0]
    B = A[np.ix_(perm, perm)]
    D = float(((A - B) ** 2).sum())
    F = int((perm == np.arange(n)).sum())
    return D / (n * (n - 1) - F * (F - 1))


def cells(args):
    """The (family, label, graphs, planted_bounds) tuples to sweep.

    MMM graphs are generated here rather than read from `data/`, deliberately:
    the family is not adopted yet, and writing it into a split before the
    evidence is in would pre-commit the decision this script exists to inform.
    """
    out = []
    for k, d in itertools.product(args.perturbations, args.densities):
        graphs, planted = [], []
        for g in range(args.graphs):
            A, sigma = sample_modular_mirror(
                args.n, num_modules=args.modules, mean_density=d,
                perturbations=k, seed=7000 + 1000 * k + 100 * int(d * 100) + g)
            graphs.append(A)
            planted.append(sprime_of(A, sigma))
        out.append(("MMM", "pert%d d%.2f" % (k, d), graphs, planted))

    for fam, d in itertools.product(args.families, args.densities):
        path = os.path.join(PROJECT_ROOT, "data/test", fam,
                            "%s_nNodes%d_density%d.p" % (fam, args.n, int(d * 100)))
        if not os.path.exists(path):
            print("skipping missing %s" % path)
            continue
        with open(path, "rb") as f:
            g = pickle.load(f)
        graphs = [np.asarray(g[k], dtype=float) for k in sorted(g)[: args.graphs]]
        # No planted symmetry in BA/ER, so there is no bound to compare against;
        # these cells exist purely to price the guidance.
        out.append((fam, "d%.2f" % d, graphs, [np.nan] * len(graphs)))
    return out


def _run(job):
    ci, ai, gi, A, iterations, runs = job
    _, mode, frac, strength = ARMS[ai]
    n = A.shape[0]
    common = dict(iterations=iterations, tenure_lo=0.63, tenure_hi=0.64,
                  runs=runs, fp=max_fixed_points(n), seed=42)
    if mode is None:
        s = robust_tabu(A, **common)[1]
    else:
        s = guided_tabu(A, centrality_type="eigenvector", beta=0.1,
                        candidate_fraction=frac, guidance_mode=mode,
                        bias_strength=strength, **common)[1]
    return ci, ai, gi, float(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--modules", type=int, default=4)
    ap.add_argument("--perturbations", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--densities", type=float, nargs="+", default=[0.15, 0.40])
    ap.add_argument("--families", nargs="+", default=["BA", "ER"])
    ap.add_argument("--graphs", type=int, default=10)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--iterations", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cs = cells(args)
    jobs = [(ci, ai, gi, A, args.iterations, args.runs)
            for ci, (_, _, graphs, _) in enumerate(cs)
            for ai in range(len(ARMS))
            for gi, A in enumerate(graphs)]

    workers = args.workers or max(1, available_cores() - 2)
    print("%d cells x %d arms x %d graphs = %d runs on %d workers"
          % (len(cs), len(ARMS), args.graphs, len(jobs), workers))

    scores = {}
    with Pool(workers) as pool:
        for i, (ci, ai, gi, s) in enumerate(pool.imap_unordered(_run, jobs, chunksize=1), 1):
            scores[(ci, ai, gi)] = s
            if i % 25 == 0 or i == len(jobs):
                print("  %d/%d" % (i, len(jobs)), flush=True)

    print()
    print("%5s %14s %11s %10s %10s %9s %8s"
          % ("fam", "cell", "arm", "S'_med", "d_vs_plain", "win%", "%<=bnd"))
    for ci, (fam, label, graphs, planted) in enumerate(cs):
        planted = np.array(planted, dtype=float)
        base = np.array([scores[(ci, 0, gi)] for gi in range(len(graphs))])
        for ai, (arm, _, _, _) in enumerate(ARMS):
            v = np.array([scores[(ci, ai, gi)] for gi in range(len(graphs))])
            d = "" if ai == 0 else "%+.5f" % float(np.median(v - base))
            w = "" if ai == 0 else "%.0f%%" % (100 * float((v < base).mean()))
            bnd = ("%.0f%%" % (100 * float((v <= planted + 1e-12).mean()))
                   if np.isfinite(planted).all() else "-")
            print("%5s %14s %11s %10.5f %10s %9s %8s"
                  % (fam, label, arm, float(np.median(v)), d, w, bnd))


if __name__ == "__main__":
    main()
