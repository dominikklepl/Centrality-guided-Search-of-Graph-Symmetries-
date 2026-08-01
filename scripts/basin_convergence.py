#!/usr/bin/env python3
"""Does BASIN converge by 2000 descent iterations, or would more help?

BASIN's iteration budget is fixed at 2000 in run_basin.py and was fixed at 1000
in the submitted search -- the mismatch compute-09 recorded, and the interval in
which the fixed-point collapse developed. The budget has never been checked
against the descent curve, so it is not known whether 2000 is where the loss
flattens or merely where someone stopped. Every other method's budget is now
justified (SA by its shipped step count, tabu by wall-time parity with SA,
pso/aco/de by SYM_POP_MAX_ITER); this is the one left asserted.

Runs the adopted configuration at a geometric ladder of budgets over the
training graphs, same seed and same restart count throughout, so a difference
between budgets is descent progress and not restart luck. Reports S' and mean
fixed points, because the fixed-point collapse is a function of budget: the
question is not only "does S' improve" but "does F run away while it does".

S' is computed directly from the returned permutation, with no rejection
applied -- the search-only F > n/2 rule would hide exactly the runaway this is
looking for.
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

BUDGETS = [500, 1000, 2000, 4000, 8000, 16000]

# The second sweep, and the one that makes the first sweep's plateau mean
# something. A run that stops early looks exactly like a run that converged: the
# 4000/8000/16000 rows of the budget sweep were byte-identical because
# early_stopping_patience=50 fired before the cap did, which is consistent both
# with "BASIN has converged" and with "patience is too tight and we are stopping
# a descent that was still working". The two are told apart by holding the cap
# high and raising patience: if S' keeps falling as patience grows, 50 was a
# premature stop wearing convergence's clothes.
PATIENCES = [25, 50, 100, 200, 400, 800]

# High enough never to bind at any patience in the ladder above -- the budget
# sweep showed the descent self-terminating around 4000 at patience=50, and the
# cap has to stay out of the way for the patience axis to be the only thing
# varying.
PATIENCE_SWEEP_MAX_ITER = 40000

SEED = 42


def sprime(A, P):
    n = A.shape[0]
    F = int(np.round(np.trace(P)))
    D = float(np.linalg.norm(A - P @ A @ P.T) ** 2)
    return D / (n * (n - 1) - F * (F - 1)), F


def one(task):
    """One (graph, budget). Torch is pinned to one thread: the pool provides the
    parallelism, and letting each worker spawn its own would oversubscribe the
    node by the worker count."""
    import torch

    torch.set_num_threads(1)
    from src.basin.opt import BASIN, multi_restart

    A, budget, patience, params = task
    opt = BASIN(
        early_stopping_patience=patience,
        A=A,
        m=params["m"],
        gamma=params["gamma"],
        learning_rate=params["learning_rate"],
        fixed_point_penalty_weight=params["fixed_point_penalty_weight"],
        beta=params["beta"],
        scheduler_factor=params["scheduler_factor"],
        scheduler_patience=params["scheduler_patience"],
        lambda_l2=params["lambda_l2"],
        lambda_ortho=params["lambda_ortho"],
        ortho_form=params.get("ortho_form", "column"),
        init_method=params["init_method"],
        max_iter=budget,
        use_GPU=False,
        seed=SEED,
    )
    t0 = time.perf_counter()
    P, _, _ = multi_restart(optimizer=opt, num_restarts=1, seed=SEED, verbose=False)
    dt = time.perf_counter() - t0
    s, F = sprime(A, P)
    return A.shape[0], budget, patience, s, F, dt


def report(rows, sizes, axis, levels, label):
    """One sweep's table. `axis` is the tuple index the sweep varies over."""
    print(f"\n{label:>7} {'n':>5} {'median S+':>11} {'mean F':>8} "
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
            print(f"{lvl:>7} {n:>5} {med:>11.5f} {mf:>8.1f} {mt:>9.2f}   {delta}",
                  flush=True)
        print(flush=True)


def main():
    sweep = sys.argv[1] if len(sys.argv) > 1 else "budget"
    if sweep not in ("budget", "patience"):
        raise SystemExit("usage: basin_convergence.py [budget|patience]")

    with open("hyperparameters/basin_hyperopt/best_params.pkl", "rb") as fh:
        params = pickle.load(fh)
    print(f"sweep : {sweep}", flush=True)
    print("config:", params, flush=True)

    batches = hc.load_graph_batches(dir="data/training/", n_batches=1)
    graphs = [A for b in batches for A in b]
    sizes = sorted({A.shape[0] for A in graphs})
    print(f"{len(graphs)} graphs, sizes {sizes}", flush=True)

    if sweep == "budget":
        # Patience at its shipped 50 throughout, so the cap is the only thing
        # moving.
        tasks = [(A, b, 50, params) for b in BUDGETS for A in graphs]
        axis, levels, label = 1, BUDGETS, "budget"
    else:
        # Cap held out of the way, patience the only thing moving.
        tasks = [(A, PATIENCE_SWEEP_MAX_ITER, p, params)
                 for p in PATIENCES for A in graphs]
        axis, levels, label = 2, PATIENCES, "patience"

    workers = available_cores()
    print(f"{len(tasks)} runs across {workers} workers", flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(one, tasks, chunksize=1), 1):
            rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    report(rows, sizes, axis, levels, label)

    out = f"results/basin_{sweep}_sweep.csv"
    os.makedirs("results", exist_ok=True)
    with open(out, "w") as fh:
        fh.write("n,max_iter,patience,sprime,fixed_points,seconds\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.8f},{r[4]},{r[5]:.4f}\n")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
