#!/usr/bin/env python3
"""What does forbidding fixed points cost, for the methods that can forbid them?

The stopping sweeps of 2026-08-01 showed that with unlimited compute the answer a
method converges to is decided by where its fixed-point cap sits rather than by
the algorithm: tabu search at n=100 reaches F = 98, exactly its `mfp = n-2`, and
scores S' = 0.0203 against 0.1203 for its own non-collapsed solution on the same
graph. That is not the metric being gamed by a shrinking denominator -- D itself
goes to 8.0 from 1184, because a near-identity almost commutes with A. It is the
`B = A` degeneracy of the objective, softened but not removed by S'.

The adopted response (Dominik, 2026-08-01) keeps the `F > n/2` rejection in the
tuning objective only and lets the tuner find a configuration that stays out of
the collapse regime, on the grounds that a method that cannot is itself a result.
This script is the companion experiment: rather than asking the tuner to avoid
the degenerate region, it removes the region entirely by running each method
under `F = 0`, and measures what that costs.

F = 0 is the clean version of the problem in two senses. The degeneracy cannot
arise at all, since the identity and every near-identity are outside the feasible
set. And the denominator of S' becomes the constant n(n-1), so S' = S exactly and
the metric question the paper carries -- which normalisation to report -- simply
does not arise.

Four arms need no code for it. SA and SGSA start from a derangement and
`check_fp` (src/annealing/sa.py:91) *refuses* a move that would exceed `mfp`
rather than penalising it, so `fp=0` is a hard feasible set. TS and SGTS are the
same by construction: `_random_start` is a derangement and the candidate scan
masks with `F_new <= mfp` (src/tabu/tabu.py:142). The relaxation family (QSA,
BASIN, PSO, DE, ACO) needs the diagonal forbidden in the relaxed variable as well
as in the rounding, and the GA family needs derangement-preserving operators;
both are handled separately.

Paired by construction: both arms of each comparison see the same graph and the
same seed, so a per-graph difference is the constraint and nothing else.

    python scripts/fp_free.py [method ...]
"""

import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "scripts"))

import hyperopt_common as hc  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402

METHODS = ("sa", "sa_centrality", "tabu", "tabu_centrality")

SEED = 42

# SA's budget, as run_annealing.py uses it. runs=4 for the plain arm equalises it
# with the guided arm's four centralities (run_annealing_centrality.py:80).
SA_STEPS = 30_000
SA_RUNS = 4

# Each tabu arm runs at its own tuned `iterations` (decision: Dominik,
# 2026-08-01 -- the budget is a tuned parameter for TS, not a shared constant).
# Both arms of *this* comparison hold it fixed, so the fp=0 / fp=None difference
# is the constraint alone; the arms are not compared against each other here.
TABU_RUNS = 4

# Parameters in the tuned pickles that this script sets itself. `iterations` is
# not among them -- it comes from the pickle.
BUDGET_KEYS = ("max_iter", "patience", "metric", "steps", "runs")


def sprime(A, P):
    n = A.shape[0]
    F = int(np.round(np.trace(P)))
    D = float(np.linalg.norm(A - P @ A @ P.T) ** 2)
    return D / (n * (n - 1) - F * (F - 1)), F


def one(task):
    A, method, fp, params = task
    n = A.shape[0]

    # Seeded per graph, not per task, so the fp=None and fp=0 arms of the same
    # graph start from the same permutation and draw from the same stream. SA
    # seeds nothing of its own -- it uses the global `random`/`np.random`.
    n_seed = int(A.sum()) % 100003
    import random as _random
    _random.seed(SEED + n_seed)
    np.random.seed(SEED + n_seed)

    t0 = time.perf_counter()
    if method == "sa":
        from src.annealing.sa import annealing
        state, _ = annealing(A, steps=SA_STEPS, runs=SA_RUNS, fp=fp, **params)
    elif method == "sa_centrality":
        from src.annealing.sa_eigenvector_two_step import annealing
        state, _ = annealing(A, steps=SA_STEPS, runs=1, fp=fp,
                             centrality_type="all", **params)
    elif method == "tabu":
        from src.tabu.tabu import robust_tabu
        state, _ = robust_tabu(
            A, iterations=int(params["iterations"]), runs=TABU_RUNS, seed=SEED,
            fp=fp,
            tenure_lo=params["tenure_lo_ratio"],
            tenure_hi=params["tenure_lo_ratio"] + params["tenure_span"])
    elif method == "tabu_centrality":
        from src.tabu.tabu_centrality import guided_tabu
        state, _ = guided_tabu(
            A, iterations=int(params["iterations"]), runs=TABU_RUNS, seed=SEED,
            fp=fp,
            tenure_lo=params["tenure_lo_ratio"],
            tenure_hi=params["tenure_lo_ratio"] + params["tenure_span"],
            centrality_type=params["centrality_type"],
            beta=params["beta"],
            candidate_fraction=params["candidate_fraction"])
    else:
        raise SystemExit(f"unknown method {method!r}")
    dt = time.perf_counter() - t0

    P = np.zeros((n, n), dtype=int)
    P[np.arange(n), np.asarray(state, dtype=int)] = 1
    s, F = sprime(A, P)
    return n, method, -1 if fp is None else fp, s, F, dt


def load_params(method):
    with open(f"hyperparameters/{method}_hyperopt/best_params.pkl", "rb") as fh:
        params = pickle.load(fh)
    for key in BUDGET_KEYS:
        params.pop(key, None)
    if method.startswith("tabu"):
        # Passed explicitly in `one`, so drop them from the kwargs.
        return params
    return params


def report(rows, methods, sizes):
    print(f"\n{'method':>16} {'n':>5} {'S+ free':>9} {'S+ capped':>10} "
          f"{'cost':>9} {'wins':>7} {'mean F cap':>11} {'s free':>8} "
          f"{'s cap':>8}", flush=True)
    for method in methods:
        for n in sizes:
            free = [r for r in rows if r[1] == method and r[2] == 0 and r[0] == n]
            cap = [r for r in rows if r[1] == method and r[2] == -1 and r[0] == n]
            if not free or not cap:
                continue
            # Rows are emitted in submission order within each (method, fp)
            # block, and the graph list is the same for both, so index i is the
            # same graph in each -- the pairing the seeding was set up for.
            mf = float(np.median([r[3] for r in free]))
            mc = float(np.median([r[3] for r in cap]))
            wins = sum(1 for a, b in zip(free, cap) if a[3] < b[3] - 1e-12)
            print(f"{method:>16} {n:>5} {mf:>9.5f} {mc:>10.5f} "
                  f"{mf - mc:>+9.5f} {wins:>4}/{len(free):<2} "
                  f"{np.mean([r[4] for r in cap]):>11.1f} "
                  f"{np.median([r[5] for r in free]):>8.2f} "
                  f"{np.median([r[5] for r in cap]):>8.2f}", flush=True)
        print(flush=True)


def main():
    methods = sys.argv[1:] or list(METHODS)
    batches = hc.load_graph_batches(dir="data/training/", n_batches=1)
    graphs = [A for b in batches for A in b]
    sizes = sorted({A.shape[0] for A in graphs})
    print(f"{len(graphs)} training graphs, sizes {sizes}", flush=True)
    print(f"methods: {methods}", flush=True)

    tasks = []
    for method in methods:
        params = load_params(method)
        print(f"{method}: {params}", flush=True)
        for fp in (None, 0):
            tasks.extend((A, method, fp, params) for A in graphs)

    workers = available_cores()
    print(f"{len(tasks)} runs across {workers} workers", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(one, tasks, chunksize=1), 1):
            rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    report(rows, methods, sizes)

    out = "results/fp_free.csv"
    os.makedirs("results", exist_ok=True)
    with open(out, "w") as fh:
        fh.write("n,method,fp,sprime,fixed_points,seconds\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.8f},{r[4]},{r[5]:.4f}\n")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
