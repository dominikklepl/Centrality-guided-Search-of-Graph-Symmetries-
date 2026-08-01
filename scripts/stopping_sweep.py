#!/usr/bin/env python3
"""Where do the population methods stop improving, and is their patience enough?

The pso/de analogue of scripts/basin_convergence.py and scripts/tabu_convergence.py,
and the third instance of the protocol adopted on 2026-08-01: every method runs
to its own stagnation stop under a cap set high enough never to bind, so runtime
is a reported property of the method rather than a budget granted to it by
whoever wrote the search space.

pso/aco/de currently share SYM_POP_MAX_ITER=2000 and SYM_POP_PATIENCE=400, fixed
across both arms so neither can buy a larger budget than the other. That fixes
the comparison *between* the arms but says nothing about whether 2000 is where
the descent ends -- exactly the question the BASIN budget sweep answered with
"no" for BASIN.

`optimize_multiple_runs` reports no iteration count, so unlike tabu the cap
cannot be read off directly. Wall time stands in for it: once patience fires
before the cap, raising the cap costs nothing, so a flat time column at a fixed
patience is the signature of a self-terminating run, and a time column still
climbing means the cap is still binding.

Usage:  stopping_sweep.py <method> [budget|patience]

Training graphs only, via the same loader and enumeration order the tuning uses.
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

def _ladder(env, default):
    """A sweep is usually run more than once: the first pass shows whether the
    ladder covered the plateau, and when it did not the next pass has to start
    where the last one stopped. Overridable so that is a qsub argument rather
    than an edit -- after the first pass pso and the guided pso were still
    improving at the top rung while both de arms had flattened by 800."""
    raw = os.environ.get(env, "").strip()
    return [int(x) for x in raw.split(",")] if raw else default


BUDGETS = _ladder("SYM_BUDGETS", [500, 1000, 2000, 4000, 8000, 16000])
PATIENCES = _ladder("SYM_PATIENCES", [50, 100, 200, 400, 800, 1600])

# High enough to stay out of the way while patience is the axis being varied.
PATIENCE_SWEEP_MAX_ITER = 40000

# The shipped patience, held constant while the cap is the axis being varied.
SHIPPED_PATIENCE = 400

RUNS = 1  # what the search evaluates with (n_runs=1 in hyperopt_population)
SEED = 42

# SA's ladders are two orders of magnitude larger because its unit is one
# evaluated move, where a pso/de iteration moves the whole population. The
# shipped budget is 30000 steps, so a cap of 500000 offers ~17x it.
SA_PATIENCES = _ladder("SYM_PATIENCES", [1000, 2000, 5000, 10000, 20000, 40000])
SA_BUDGETS = _ladder("SYM_BUDGETS", [7500, 15000, 30000, 60000, 120000, 240000])
SA_PATIENCE_SWEEP_MAX_ITER = int(os.environ.get("SYM_SA_MAX_ITER", 500000))
SA_SHIPPED_PATIENCE = 10000  # nothing shipped; the middle of the ladder
SA_RUNS = 4  # what run_annealing.py evaluates with

SA_METHODS = ("sa", "sa_centrality")

# The keys a method's tuned pkl carries that are budget rather than
# configuration -- stripped so the sweep, not the pickle, sets them.
BUDGET_KEYS = ("max_iter", "patience", "metric")


def load_optimize(method):
    if method == "pso":
        from src.pso.pso import optimize_multiple_runs
    elif method == "pso_centrality":
        from src.pso.pso_centrality import optimize_multiple_runs
    elif method == "de":
        from src.de.de import optimize_multiple_runs
    elif method == "de_centrality":
        from src.de.de_centrality import optimize_multiple_runs
    else:
        raise SystemExit(f"unknown method {method!r}")
    return optimize_multiple_runs


def sprime(A, P):
    n = A.shape[0]
    F = int(np.round(np.trace(P)))
    D = float(np.linalg.norm(A - P @ A @ P.T) ** 2)
    return D / (n * (n - 1) - F * (F - 1)), F


def one_sa(task):
    A, budget, patience, params, method = task
    n_seed = int(A.sum()) % 100003  # graph identity, stable across rungs
    if method == "sa":
        from src.annealing.sa import annealing
        # runs=4 is what run_annealing.py uses, to equalise the budget with the
        # guided arm's four centralities.
        kw = {"runs": SA_RUNS}
    else:
        from src.annealing.sa_eigenvector_two_step import annealing
        # centrality_type="all" anneals four times internally, so runs stays 1 --
        # the convention of run_annealing_centrality.py:80.
        kw = {"runs": 1, "centrality_type": "all"}

    # SA seeds nothing of its own -- it draws from the global `random` and
    # `np.random` streams -- so without this every rung of the ladder is an
    # independent random run and the sweep measures restart luck as much as
    # patience. Seeding per graph rather than per task pairs the rungs: every
    # patience sees the same initial permutation and the same stream, so they
    # only diverge where the stopping rule actually changed a decision.
    import random as _random
    _random.seed(SEED + n_seed)
    np.random.seed(SEED + n_seed)

    stats = {}
    t0 = time.perf_counter()
    state, _ = annealing(A, steps=budget, patience=patience, stats=stats,
                         **params, **kw)
    dt = time.perf_counter() - t0

    n = A.shape[0]
    P = np.zeros((n, n), dtype=int)
    P[np.arange(n), np.asarray(state, dtype=int)] = 1
    s, F = sprime(A, P)
    return n, budget, patience, s, F, dt


def one(task):
    A, budget, patience, params, method = task
    if method in SA_METHODS:
        return one_sa(task)
    optimize = load_optimize(method)
    t0 = time.perf_counter()
    P, _, _ = optimize(A, n_runs=RUNS, seed=SEED, max_iter=budget,
                       patience=patience, **params)
    dt = time.perf_counter() - t0
    s, F = sprime(A, np.asarray(P))
    return A.shape[0], budget, patience, s, F, dt


def report(rows, sizes, axis, levels, label):
    print(f"\n{label:>9} {'n':>5} {'median S+':>11} {'mean F':>8} "
          f"{'median s':>9}   {'dS+ vs prev':>12}", flush=True)
    prev = {}
    for lvl in levels:
        for n in sizes:
            sel = [r for r in rows if r[axis] == lvl and r[0] == n]
            med = float(np.median([r[3] for r in sel]))
            mf = float(np.mean([r[4] for r in sel]))
            mt = float(np.median([r[5] for r in sel]))
            delta = "" if n not in prev else f"{med - prev[n]:+12.5f}"
            prev[n] = med
            print(f"{lvl:>9} {n:>5} {med:>11.5f} {mf:>8.1f} {mt:>9.2f}   {delta}",
                  flush=True)
        print(flush=True)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: stopping_sweep.py <method> [budget|patience]")
    method = sys.argv[1]
    sweep = sys.argv[2] if len(sys.argv) > 2 else "patience"
    if sweep not in ("budget", "patience"):
        raise SystemExit("usage: stopping_sweep.py <method> [budget|patience]")

    path = f"hyperparameters/{method}_hyperopt/best_params.pkl"
    with open(path, "rb") as fh:
        params = pickle.load(fh)
    for key in BUDGET_KEYS:
        params.pop(key, None)
    print(f"method: {method}   sweep: {sweep}", flush=True)
    print("config:", params, flush=True)

    batches = hc.load_graph_batches(dir="data/training/", n_batches=1)
    graphs = [A for b in batches for A in b]
    sizes = sorted({A.shape[0] for A in graphs})
    print(f"{len(graphs)} training graphs, sizes {sizes}", flush=True)

    sa = method in SA_METHODS
    if sweep == "budget":
        levels = SA_BUDGETS if sa else BUDGETS
        held = SA_SHIPPED_PATIENCE if sa else SHIPPED_PATIENCE
        tasks = [(A, b, held, params, method) for b in levels for A in graphs]
        axis = 1
    else:
        levels = SA_PATIENCES if sa else PATIENCES
        cap = SA_PATIENCE_SWEEP_MAX_ITER if sa else PATIENCE_SWEEP_MAX_ITER
        tasks = [(A, cap, p, params, method) for p in levels for A in graphs]
        axis = 2

    workers = available_cores()
    print(f"{len(tasks)} runs across {workers} workers", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(one, tasks, chunksize=1), 1):
            rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    report(rows, sizes, axis, levels, sweep)

    # The ladder is in the name so a follow-up pass over a higher range cannot
    # silently overwrite the pass that motivated it.
    out = f"results/{method}_{sweep}_sweep_{levels[0]}_{levels[-1]}.csv"
    os.makedirs("results", exist_ok=True)
    with open(out, "w") as fh:
        fh.write("n,max_iter,patience,sprime,fixed_points,seconds\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.8f},{r[4]},{r[5]:.4f}\n")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
