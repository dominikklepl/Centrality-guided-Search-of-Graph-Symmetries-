#!/usr/bin/env python3
"""Per-graph fixed-point audit of a tuned configuration on the training set.

A configuration can score well on S' either by finding a genuinely symmetric
permutation or by parking near the identity: a swap of two twin nodes has
D = 0 over a denominator of only 4n-6, so S' = 0 exactly. The tuning objective
rejects F > n/2 (hyperopt_common.REJECT_SCORE), which bars the extreme case but
says nothing about a configuration that sits just under the cap.

This prints, per graph, the fixed-point count of the returned permutation next
to n/2 and the resulting S', so the two explanations can be told apart.

    python scripts/audit_fixed_points.py tabu tabu_centrality sa sa_centrality
"""

import argparse
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "scripts"))

import hyperopt_common as hc  # noqa: E402


def run_tabu(A, params, guided):
    from src.tabu.tabu import robust_tabu
    from src.tabu.tabu_centrality import guided_tabu
    common = dict(
        iterations=int(params["iterations"]),
        tenure_lo=params["tenure_lo_ratio"],
        tenure_hi=params["tenure_lo_ratio"] + params["tenure_span"],
        runs=4,
        seed=42,
    )
    if guided:
        state, _ = guided_tabu(
            A, centrality_type=params["centrality_type"], beta=params["beta"],
            candidate_fraction=params["candidate_fraction"], **common)
    else:
        state, _ = robust_tabu(A, **common)
    return state


def run_sa(A, params, guided):
    # Same calls the searches make (scripts/hyperopt_sa.py, hyperopt_sa_centrality.py),
    # so the fixed-point counts here are the ones the tuning objective saw.
    if guided:
        from src.annealing.sa_eigenvector_two_step import annealing
        state, _ = annealing(
            a=A, b=None, temp=params["temp"], steps=30000,
            division_constant=params["division_constant"],
            probability_constant=params["probability_constant"],
            centrality_type=params.get("centrality_type", "all"))
    else:
        from src.annealing.sa import annealing
        state, _ = annealing(a=A, b=None, temp=params["temp"], steps=30000, runs=4)
    return state


RUNNERS = {
    "tabu": (run_tabu, False),
    "tabu_centrality": (run_tabu, True),
    "sa": (run_sa, False),
    "sa_centrality": (run_sa, True),
}


def audit(method, params, graphs, workers):
    runner, guided = RUNNERS[method]
    tasks = [(A, params, guided) for A in graphs]
    states = hc.map_graphs(runner, tasks, workers)

    rows = []
    for A, state in zip(graphs, states):
        n = A.shape[0]
        P = hc.perm_to_matrix(state, n)
        m = hc.symmetry_metrics(A, P)
        # D is kept alongside S': D = 0 is an exact automorphism, and pairing it
        # with F says whether that automorphism is a genuine one or the twin-swap
        # corner (F close to n).
        rows.append((n, m["fixed_points"], m["S_prime"], m["D"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("methods", nargs="+", choices=sorted(RUNNERS))
    ap.add_argument("--params-dir", default="hyperparameters",
                    help="root holding {method}_hyperopt/best_params.pkl")
    ap.add_argument("--suffix", default="", help="hyperparameter directory suffix")
    ap.add_argument("--data-dir", default="data/training/")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    graphs = [A for batch in hc.load_graph_batches(dir=args.data_dir, n_batches=1)
              for A in batch]
    print(f"{len(graphs)} graphs from {args.data_dir}")

    import pickle
    for method in args.methods:
        path = os.path.join(PROJECT_ROOT, args.params_dir,
                            f"{method}_hyperopt{args.suffix}", "best_params.pkl")
        with open(path, "rb") as f:
            params = pickle.load(f)
        rows = audit(method, params, graphs, args.workers)

        print(f"\n=== {method}  ({os.path.relpath(path, PROJECT_ROOT)})")
        print(f"    {params}")
        for size in sorted({n for n, _, _, _ in rows}):
            at = [(f, s, d) for n, f, s, d in rows if n == size]
            fps = np.array([f for f, _, _ in at], dtype=float)
            sp = np.array([s for _, s, _ in at])
            ds = np.array([d for _, _, d in at])
            over = int((fps > size / 2).sum())
            print(f"    n={size:3d}  graphs={len(at):3d}  "
                  f"F: mean {fps.mean():6.2f} max {fps.max():3.0f} of n/2={size/2:5.1f}  "
                  f"over cap: {over:2d}  S' mean {sp.mean():.4f} min {sp.min():.4f}  "
                  f"exact (D=0): {int((ds == 0).sum())}")
        fps = np.array([f for _, f, _, _ in rows], dtype=float)
        sp = np.array([s for _, _, s, _ in rows])
        print(f"    all      graphs={len(rows):3d}  mean F {fps.mean():6.2f}   "
              f"mean S' {sp.mean():.4f}")
        exact = [(n, f) for n, f, _, d in rows if d == 0]
        if exact:
            print(f"    exact automorphisms (D=0), as (n, F): {exact}")


if __name__ == "__main__":
    main()
