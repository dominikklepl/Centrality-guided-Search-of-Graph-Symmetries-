"""Mask versus bias: does soft guidance help a taboo search where hard guidance cannot?

The SGTS null result has a mechanical explanation, and this script tests it.

SGTS carries two guidance mechanisms and they are not equivalent:

* mask -- keep only the top `candidate_fraction` of swaps by centrality
  similarity and never scan the rest. This is *exclusionary*: if the true partner
  falls outside the kept set, no amount of search recovers it. On the V2 test set
  `scripts/probe_modular_mirror.py`-style partner coverage shows the LRM offers no
  fraction at which this is safe -- at rew0 the partner is uniquely pinned
  (hit@1% = 1.00, so the mask is redundant) and at rew3 eigenvector hit@25% is
  0.20, so a mask at 0.25 discards the answer for four nodes in five.
* bias -- scan the whole neighbourhood as usual and shift the *ranking* by
  `bias_strength` standard deviations of candidate S'. Nothing is excluded, so a
  weak or wrong signal costs a worse ordering, never reachability.

The second is the mechanism SA and GA have always used: both build a full-support
probability distribution over candidates from the similarity matrix
(`sa_eigenvector_two_step.move`, `individual.py`'s `possibilities`), and neither
can rule a swap out. If the exclusion is what breaks SGTS, then bias at a
meaningful strength should behave differently from the mask -- and the tuned
configuration, which drove `candidate_fraction` to 0.96 and `bias_strength` to
0.011, has effectively switched *both* off, so it cannot answer the question.

The testbed is the modular mirror rather than the LRM, deliberately. On the LRM
plain TS already reaches S' = 0 on every rew0 graph and 50% of rew1, so there is
no headroom for any guidance to close and the comparison is uninformative by
construction. The modular mirror at `perturbations` 4-8 is the one family with
both headroom (plain TS lands above the planted bound) and class-level guidance
signal (eigenvector hit@5% around 0.34-0.50, degree at chance).

    python scripts/probe_guidance_mechanism.py
    python scripts/probe_guidance_mechanism.py --perturbations 8 --graphs 10
"""
import argparse
import os
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.data.modular_mirror import sample_modular_mirror  # noqa: E402
from src.tabu.tabu import robust_tabu  # noqa: E402
from src.tabu.tabu_centrality import guided_tabu  # noqa: E402
from src.utils.objective import max_fixed_points  # noqa: E402


def sprime_of(A, perm):
    n = A.shape[0]
    B = A[np.ix_(perm, perm)]
    D = float(((A - B) ** 2).sum())
    F = int((perm == np.arange(n)).sum())
    return D / (n * (n - 1) - F * (F - 1))


def arms(n, runs, iterations):
    """The arms to compare, as `(label, callable(A) -> S')`.

    `mask@q` restricts to the top `q` of candidates with no ranking shift;
    `bias@s` keeps the whole neighbourhood and shifts the ranking by `s` SDs.
    The tuned SGTS configuration sits at mask 0.96 / bias 0.011, i.e. neither,
    which is why it is included as its own arm rather than as the guided baseline.
    """
    common = dict(iterations=iterations, tenure_lo=0.63, tenure_hi=0.64,
                  runs=runs, fp=max_fixed_points(n), seed=42)

    def plain(A):
        return robust_tabu(A, **common)[1]

    def guided(mode, frac, strength):
        def run(A):
            return guided_tabu(A, centrality_type="eigenvector", beta=0.1,
                               candidate_fraction=frac, guidance_mode=mode,
                               bias_strength=strength, **common)[1]
        return run

    return [
        ("plain TS", plain),
        ("mask@0.05", guided("mask", 0.05, 0.0)),
        ("mask@0.25", guided("mask", 0.25, 0.0)),
        ("bias@0.5", guided("bias", 1.0, 0.5)),
        ("bias@2.0", guided("bias", 1.0, 2.0)),
        ("tuned (0.96/0.011)", guided("both", 0.96, 0.010935378465835954)),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--modules", type=int, default=4)
    ap.add_argument("--perturbations", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--graphs", type=int, default=5)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--iterations", type=int, default=30000)
    ap.add_argument("--density", type=float, default=0.15)
    args = ap.parse_args()

    print("modular mirror n=%d c=%d density=%.2f | %d graphs, %d iters x %d runs"
          % (args.n, args.modules, args.density, args.graphs,
             args.iterations, args.runs))

    for k in args.perturbations:
        graphs, planted = [], []
        for g in range(args.graphs):
            A, sigma = sample_modular_mirror(
                args.n, num_modules=args.modules, mean_density=args.density,
                perturbations=k, seed=1000 * args.modules + 10 * k + g)
            graphs.append(A)
            planted.append(sprime_of(A, sigma))

        print()
        print("perturbations=%d  planted bound (median) = %.5f" % (k, np.median(planted)))
        print("%20s %10s %10s %9s %9s"
              % ("arm", "S'_med", "S'_best", "%<=bound", "s/graph"))
        base = None
        for label, fn in arms(args.n, args.runs, args.iterations):
            t0 = time.time()
            vals = np.array([fn(A) for A in graphs])
            dt = (time.time() - t0) / len(graphs)
            if base is None:
                base = vals
            # Paired against plain TS on the same graphs: the median of the
            # per-graph difference, not the difference of medians.
            delta = "" if label == "plain TS" else "  vs plain: %+.5f (%.0f%% wins)" % (
                float(np.median(vals - base)), 100 * float((vals < base).mean()))
            print("%20s %10.5f %10.5f %8.0f%% %9.1f%s"
                  % (label, float(np.median(vals)), float(vals.min()),
                     100 * float((vals <= np.array(planted) + 1e-12).mean()), dt, delta))


if __name__ == "__main__":
    main()
