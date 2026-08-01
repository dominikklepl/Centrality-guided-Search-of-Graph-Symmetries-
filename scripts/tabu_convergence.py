#!/usr/bin/env python3
"""Where does tabu search stop improving, and is patience=50 enough?

The tabu analogue of scripts/basin_convergence.py, and the second instance of
the protocol adopted on 2026-08-01: every method runs to its own stagnation stop
under a cap set high enough never to bind, so runtime is a reported property of
the method rather than a budget granted to it by whoever wrote the search space.

Tabu is the one method with no shipped patience -- `robust_tabu`'s `patience`
defaults to None, meaning "never stop early" -- so unlike BASIN (50), GA (50) and
pso/aco/de (400) there is no incumbent value to inherit. This picks one.

Both questions are answered by a single sweep because `stats` reports
`iterations_used` against `iterations_offered`:

* **Is the cap high enough?** If a run used every iteration it was offered, the
  cap bound and patience never fired -- the run was truncated, not converged.
  The `cap-bound` column is the fraction of graphs where that happened, and it
  has to be 0 for the rest of the table to mean anything.
* **Is patience large enough?** If S' keeps falling as patience rises, the
  smaller values were stopping a descent that was still working.

Training graphs only, via the same loader and the same enumeration order the
tuning uses. The tenure parameters come from the current tuned configuration,
which is mildly circular -- a tuned config is being used to choose a stopping
rule -- but the circularity is bounded and deliberate: the cap is chosen so that
it never binds, and a parameter that never binds cannot influence any result.
This is a sanity check on the protocol, not a reported result.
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
    than an edit -- the first tabu pass was still improving at every rung."""
    raw = os.environ.get(env, "").strip()
    return [int(x) for x in raw.split(",")] if raw else default


PATIENCES = _ladder("SYM_PATIENCES", [25, 50, 100, 200, 400, 800])

# Offered per run, high enough that patience is expected to fire first at every
# level of the ladder. Whether it actually did is measured, not assumed -- see
# the cap-bound column.
MAX_ITER = 200_000

RUNS = 4
SEED = 42


def sprime(A, P):
    n = A.shape[0]
    F = int(np.round(np.trace(P)))
    D = float(np.linalg.norm(A - P @ A @ P.T) ** 2)
    return D / (n * (n - 1) - F * (F - 1)), F


def one(task):
    from src.tabu.tabu import robust_tabu

    A, patience, params = task
    stats = {}
    t0 = time.perf_counter()
    best_state, _ = robust_tabu(
        A,
        iterations=MAX_ITER,
        tenure_lo=params["tenure_lo_ratio"],
        tenure_hi=params["tenure_lo_ratio"] + params["tenure_span"],
        runs=RUNS,
        seed=SEED,
        fp=None,  # n-2, the cap SA uses and the runners apply at evaluation
        patience=patience,
        stats=stats,
    )
    dt = time.perf_counter() - t0

    n = A.shape[0]
    P = np.zeros((n, n), dtype=int)
    P[np.arange(n), np.asarray(best_state, dtype=int)] = 1
    s, F = sprime(A, P)
    bound = int(stats["iterations_used"] >= stats["iterations_offered"])
    return n, patience, s, F, dt, stats["iterations_used"], bound


def main():
    with open("hyperparameters/tabu_hyperopt/best_params.pkl", "rb") as fh:
        params = pickle.load(fh)
    print("config:", params, flush=True)
    print(f"cap: {MAX_ITER} iterations offered per run, runs={RUNS}", flush=True)

    batches = hc.load_graph_batches(dir="data/training/", n_batches=1)
    graphs = [A for b in batches for A in b]
    sizes = sorted({A.shape[0] for A in graphs})
    print(f"{len(graphs)} training graphs, sizes {sizes}", flush=True)

    tasks = [(A, p, params) for p in PATIENCES for A in graphs]
    workers = available_cores()
    print(f"{len(tasks)} runs across {workers} workers", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(one, tasks, chunksize=1), 1):
            rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    print(f"\n{'patience':>9} {'n':>5} {'median S+':>11} {'mean F':>8} "
          f"{'median s':>9} {'med iters':>10} {'cap-bound':>10}   "
          f"{'dS+ vs prev':>12}", flush=True)
    prev = {}
    for p in PATIENCES:
        for n in sizes:
            sel = [r for r in rows if r[1] == p and r[0] == n]
            med = float(np.median([r[2] for r in sel]))
            mf = float(np.mean([r[3] for r in sel]))
            mt = float(np.median([r[4] for r in sel]))
            mi = float(np.median([r[5] for r in sel]))
            cb = float(np.mean([r[6] for r in sel]))
            delta = "" if n not in prev else f"{med - prev[n]:+12.5f}"
            prev[n] = med
            print(f"{p:>9} {n:>5} {med:>11.5f} {mf:>8.1f} {mt:>9.2f} "
                  f"{mi:>10.0f} {cb:>10.2f}   {delta}", flush=True)
        print(flush=True)

    # The ladder is in the name so a follow-up pass over a higher range cannot
    # silently overwrite the pass that motivated it.
    out = f"results/tabu_patience_sweep_{PATIENCES[0]}_{PATIENCES[-1]}.csv"
    os.makedirs("results", exist_ok=True)
    with open(out, "w") as fh:
        fh.write("n,patience,sprime,fixed_points,seconds,iterations_used,"
                 "cap_bound\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]:.8f},{r[3]},{r[4]:.4f},{r[5]},"
                     f"{r[6]}\n")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
