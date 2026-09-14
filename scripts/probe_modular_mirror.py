"""Is the modular-mirror family in the regime where guidance can pay off?

Three things have to hold at once for a planted-symmetry family to be a useful
test of centrality guidance, and each is measured here.

1. The optimum is known. At zero perturbation the half-swap gives S' = 0,
which is the global minimum because S' >= 0. Reported as `S'_planted`.

2. The search is not trivial. The plain arm should *not* reach S' = 0 on
every graph. On the rewired LRM it does, on all 800 unrewired test graphs, which
is why that family cannot separate methods.

3. The centralities identify a class, not a node and not nothing. This is
the balance the family is built around, and it is what `partner_rank` measures:
for each node i, where does its true partner sigma(i) sit in the list of all
nodes ordered by centrality similarity to i?

    rank 1 for nearly every node   -> greedy centrality matching solves it;
                                      the search is irrelevant
    rank uniform over n            -> the centrality carries nothing;
                                      guidance cannot help
    rank concentrated in the top
    few percent, but rarely 1      -> the useful regime: guidance prunes the
                                      neighbourhood hard, the search still has
                                      to resolve within the surviving class

Because an automorphism preserves centrality exactly, at zero perturbation the
partner's centrality *difference* is 0 -- so it is always tied for rank 1. Ties
are what carry the information: `hit@q` counts a node as covered when its
partner falls in the most-similar q fraction, resolving ties pessimistically
(the partner is placed last among equals). That is the same quantity
`tabu_centrality.make_guidance` thresholds with `candidate_fraction`, so a low
`hit@0.05` means guidance at that fraction would be discarding the right answer.

    python scripts/probe_modular_mirror.py
    python scripts/probe_modular_mirror.py --modules 2 4 8 --perturbations 0 8
"""
import argparse
import os
import sys
import time

import numpy as np
import networkx as nx

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.data.modular_mirror import sample_modular_mirror  # noqa: E402
from src.tabu.tabu import robust_tabu  # noqa: E402
from src.tabu.tabu_centrality import CENTRALITIES, centrality_values  # noqa: E402
from src.utils.objective import max_fixed_points  # noqa: E402

QUANTILES = (0.01, 0.05, 0.25)


def sprime_of(A, perm):
    n = A.shape[0]
    B = A[np.ix_(perm, perm)]
    D = float(((A - B) ** 2).sum())
    F = int((perm == np.arange(n)).sum())
    return D / (n * (n - 1) - F * (F - 1))


def partner_coverage(values, sigma):
    """`hit@q` for one centrality: is the true partner inside the top q fraction?

    Ties are resolved pessimistically -- the partner is ranked behind every node
    with an equal centrality difference -- so a family that "identifies" partners
    only by putting a hundred nodes at the same value gets no credit for it.
    """
    n = len(values)
    diff = np.abs(values[:, None] - values[None, :])
    np.fill_diagonal(diff, np.inf)  # a node is never its own candidate
    partner_diff = diff[np.arange(n), sigma]
    strictly_better = (diff < partner_diff[:, None]).sum(axis=1)
    ties = (diff == partner_diff[:, None]).sum(axis=1)
    worst_rank = strictly_better + ties  # 1-based, partner last among equals
    return {q: float((worst_rank <= max(1, int(q * n))).mean()) for q in QUANTILES}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--modules", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--perturbations", type=int, nargs="+", default=[0])
    ap.add_argument("--graphs", type=int, default=5)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--iterations", type=int, default=30000)
    ap.add_argument("--density", type=float, default=0.15)
    ap.add_argument("--no-flatten", action="store_true")
    args = ap.parse_args()

    print("modular mirror: n=%d density=%.2f flatten=%s  |  %d graphs, tabu %d iters x %d runs"
          % (args.n, args.density, not args.no_flatten, args.graphs,
             args.iterations, args.runs))
    print()
    hdr = ("%3s %4s %8s %10s %10s %7s %9s %9s"
           % ("c", "pert", "deg_CV", "S'_planted", "S'_tabu", "%S'=0", "s/graph", "modularity"))
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for c in args.modules:
        for k in args.perturbations:
            planted, tabu_s, times, degcv, mods = [], [], [], [], []
            cov = {name: {q: [] for q in QUANTILES} for name in CENTRALITIES}
            for g in range(args.graphs):
                A, sigma = sample_modular_mirror(
                    args.n, num_modules=c, mean_density=args.density,
                    perturbations=k, flatten=not args.no_flatten,
                    seed=1000 * c + 10 * k + g,
                )
                deg = A.sum(axis=1)
                degcv.append(deg.std() / deg.mean())
                G = nx.from_numpy_array(A)
                m = args.n // 2
                # Modularity of the planted two-hemisphere split, a coarse check
                # that mirroring did not wash the module structure out.
                mods.append(nx.community.modularity(
                    G, [set(range(m)), set(range(m, args.n))]))
                planted.append(sprime_of(A, sigma))

                for name in CENTRALITIES:
                    try:
                        vals = np.asarray(centrality_values(A, name), dtype=float)
                    except Exception:
                        continue
                    hits = partner_coverage(vals, sigma)
                    for q, v in hits.items():
                        cov[name][q].append(v)

                t0 = time.time()
                _, s = robust_tabu(
                    A, iterations=args.iterations, tenure_lo=0.63, tenure_hi=0.64,
                    runs=args.runs, fp=max_fixed_points(args.n), seed=42,
                )
                times.append(time.time() - t0)
                tabu_s.append(s)

            tabu_s = np.array(tabu_s)
            print("%3d %4d %8.3f %10.2e %10.4f %6.0f%% %9.1f %10.3f"
                  % (c, k, float(np.mean(degcv)), max(planted),
                     float(np.median(tabu_s)), 100 * float((tabu_s < 1e-12).mean()),
                     float(np.median(times)), float(np.mean(mods))))
            rows.append((c, k, cov))

    print()
    print("partner coverage -- hit@q, fraction of nodes whose true partner is")
    print("inside the q most centrality-similar candidates (ties pessimistic):")
    print()
    print("%3s %4s %14s %8s %8s %8s" % ("c", "pert", "centrality", "hit@1%", "hit@5%", "hit@25%"))
    for c, k, cov in rows:
        for name in CENTRALITIES:
            if not cov[name][QUANTILES[0]]:
                continue
            print("%3d %4d %14s %8.2f %8.2f %8.2f"
                  % (c, k, name,
                     float(np.mean(cov[name][0.01])),
                     float(np.mean(cov[name][0.05])),
                     float(np.mean(cov[name][0.25]))))


if __name__ == "__main__":
    main()
