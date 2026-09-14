"""Does per-instance guidance selection pay for itself at equal total budget?

This is the experiment that decides whether `src/tabu/hybrid.py` is a
contribution or a rounding error, and it is built around the objection a
reviewer will raise first: a method that tries four configurations and keeps the
best is trivially better than one that tries a single configuration, if it is
given four times the compute. So every arm here gets the same total
iterations, `runs * iterations`, and the plain arm spends all of it on
restarts of its own.

Four methods, one budget:

* `plain`      -- `robust_tabu`, the full budget as `runs` restarts. The bar.
* `sgts_tuned` -- the adopted SGTS configuration (mask 0.96, bias 0.011), which
                  is what V2 currently reports and has both channels near-off.
* `bias_fixed` -- the best *static* guidance the sweep found for the modular
                  mirror. This is the arm that shows the cost of a single
                  configuration: it should beat plain on MMM and lose on BA/ER.
* `hybrid`     -- racing selection over the four default arms.

The claim being tested is narrow and falsifiable: `hybrid` should track
`bias_fixed` on MMM and `plain` on BA/ER, without being told which family it is
looking at. If it instead sits between them everywhere, the selection is not
working and the honest conclusion is that per-instance adaptation costs more in
wasted exploration than it recovers -- in which case this file is the evidence
for dropping the method rather than for reporting it.

`selected` reports how often the hybrid's chosen arm was `plain`; on BA and ER
that number should be high and on MMM low.

    python scripts/probe_hybrid_budget.py
    python scripts/probe_hybrid_budget.py --graphs 20 --workers 6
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
from src.tabu.hybrid import DEFAULT_ARMS, hybrid_tabu  # noqa: E402
from src.tabu.tabu import robust_tabu  # noqa: E402
from src.tabu.tabu_centrality import guided_tabu  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402
from src.utils.objective import max_fixed_points  # noqa: E402

METHODS = ("plain", "sgts_tuned", "bias_fixed", "hybrid")

# The adopted SGTS configuration, for reference rather than for re-tuning.
SGTS_FRACTION, SGTS_BIAS = 0.96, 0.010935378465835954


def sprime_of(A, perm):
    n = A.shape[0]
    B = A[np.ix_(perm, perm)]
    D = float(((A - B) ** 2).sum())
    F = int((perm == np.arange(n)).sum())
    return D / (n * (n - 1) - F * (F - 1))


def cells(args):
    out = []
    for k, d in itertools.product(args.perturbations, args.densities):
        graphs, planted = [], []
        for g in range(args.graphs):
            A, sigma = sample_modular_mirror(
                args.n, num_modules=4, mean_density=d, perturbations=k,
                seed=7000 + 1000 * k + 100 * int(d * 100) + g)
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
        out.append((fam, "d%.2f" % d, graphs, [np.nan] * len(graphs)))
    return out


def _run(job):
    ci, mi, gi, A, runs, iterations = job
    method = METHODS[mi]
    n = A.shape[0]
    common = dict(iterations=iterations, tenure_lo=0.63, tenure_hi=0.64,
                  fp=max_fixed_points(n), seed=42)
    picked = ""
    if method == "plain":
        s = robust_tabu(A, runs=runs, **common)[1]
    elif method == "sgts_tuned":
        s = guided_tabu(A, runs=runs, centrality_type="eigenvector", beta=0.1,
                        candidate_fraction=SGTS_FRACTION, guidance_mode="both",
                        bias_strength=SGTS_BIAS, **common)[1]
    elif method == "bias_fixed":
        s = guided_tabu(A, runs=runs, centrality_type="eigenvector", beta=0.1,
                        candidate_fraction=1.0, guidance_mode="bias",
                        bias_strength=1.0, **common)[1]
    else:
        st = {}
        s = hybrid_tabu(A, runs=runs, centrality_type="eigenvector", beta=0.1,
                        arms=DEFAULT_ARMS, policy="racing", r0_frac=0.5,
                        budget=runs * iterations, stats=st, **common)[1]
        picked = st["selected_arm"]
    return ci, mi, gi, float(s), picked


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--perturbations", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--densities", type=float, nargs="+", default=[0.15, 0.40])
    ap.add_argument("--families", nargs="+", default=["BA", "ER"])
    ap.add_argument("--graphs", type=int, default=10)
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--iterations", type=int, default=11250,
                    help="per restart; runs * iterations is the shared budget")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cs = cells(args)
    jobs = [(ci, mi, gi, A, args.runs, args.iterations)
            for ci, (_, _, graphs, _) in enumerate(cs)
            for mi in range(len(METHODS))
            for gi, A in enumerate(graphs)]

    workers = args.workers or max(1, available_cores() - 2)
    print("budget = %d restarts x %d iterations = %d per graph per method"
          % (args.runs, args.iterations, args.runs * args.iterations))
    print("%d cells x %d methods x %d graphs = %d runs on %d workers"
          % (len(cs), len(METHODS), args.graphs, len(jobs), workers))

    scores, picks = {}, {}
    with Pool(workers) as pool:
        for i, (ci, mi, gi, s, pick) in enumerate(
                pool.imap_unordered(_run, jobs, chunksize=1), 1):
            scores[(ci, mi, gi)] = s
            if pick:
                picks[(ci, gi)] = pick
            if i % 25 == 0 or i == len(jobs):
                print("  %d/%d" % (i, len(jobs)), flush=True)

    print()
    print("%5s %14s %12s %10s %10s %8s %8s"
          % ("fam", "cell", "method", "S'_med", "d_vs_plain", "win%", "%<=bnd"))
    for ci, (fam, label, graphs, planted) in enumerate(cs):
        planted = np.array(planted, dtype=float)
        base = np.array([scores[(ci, 0, gi)] for gi in range(len(graphs))])
        for mi, method in enumerate(METHODS):
            v = np.array([scores[(ci, mi, gi)] for gi in range(len(graphs))])
            d = "" if mi == 0 else "%+.5f" % float(np.median(v - base))
            w = "" if mi == 0 else "%.0f%%" % (100 * float((v < base).mean()))
            bnd = ("%.0f%%" % (100 * float((v <= planted + 1e-12).mean()))
                   if np.isfinite(planted).all() else "-")
            print("%5s %14s %12s %10.5f %10s %8s %8s"
                  % (fam, label, method, float(np.median(v)), d, w, bnd))
        chosen = [picks[(ci, gi)] for gi in range(len(graphs)) if (ci, gi) in picks]
        if chosen:
            counts = {a: chosen.count(a) for a in sorted(set(chosen))}
            print("%5s %14s %12s %s" % ("", "", "selected", counts))


if __name__ == "__main__":
    main()
