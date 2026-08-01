#!/usr/bin/env python3
"""What the wide rounding pool buys BASIN, on the training graphs.

Isolates change (B) from the memetic composition. The memetic arm freezes
`rounding="wide"`, so without this its contribution is confounded with the
taboo-search refinement.

Run on the *training* set rather than the test set: BASIN's test-set numbers are
already recorded, and a rounding ablation is a design question, not a result.

    python scripts/ablate_rounding.py --restarts 3 --workers 32
"""

import argparse
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.basin.opt import BASIN  # noqa: E402
from src.utils.experiment_utils import hyperparams_path  # noqa: E402

import hyperopt_common as hc  # noqa: E402


def basin_kwargs(params):
    m = params["m"] if params.get("m_is_ratio", False) else int(params["m"])
    return dict(
        m=m,
        gamma=params.get("gamma", 0.0),
        learning_rate=params["learning_rate"],
        fixed_point_penalty_weight=params["fixed_point_penalty_weight"],
        beta=params["beta"],
        lambda_l2=params.get("lambda_l2", 0.0),
        lambda_ortho=params.get("lambda_ortho", 0.0),
        ortho_form=params.get("ortho_form", "column"),
        scheduler_factor=params.get("scheduler_factor"),
        scheduler_patience=params.get("scheduler_patience", 10),
        init_method=params.get("init_method", "random"),
        max_iter=2000,
        use_GPU=False,
    )


def one_graph(A, params, restarts, seed):
    """Best S' over `restarts` descents, under each rounding pool.

    The same seed sequence drives both arms, so the two see the *same* soft
    matrices and the comparison isolates the rounding rather than the descent.
    """
    kw = basin_kwargs(params)
    out = {}
    for mode in ("standard", "wide"):
        best = float("inf")
        for r in range(restarts):
            opt = BASIN(A=A, rounding=mode, seed=seed + r, **kw)
            P, _, _ = opt.fit()
            perm = np.argmax(P, axis=1)
            m = hc.symmetry_metrics(A, hc.perm_to_matrix(perm, A.shape[0]))
            best = min(best, m["S_prime"])
        out[mode] = best
    return out["standard"], out["wide"], int(A.shape[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--restarts", type=int, default=3)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--data-dir", default="data/training/")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    with open(hyperparams_path("basin"), "rb") as fh:
        params = pickle.load(fh)

    workers = args.workers
    if workers <= 0:
        from src.utils.cluster import available_cores

        workers = available_cores()

    graphs = [A for _, _, A in hc.iter_graphs(hc.get_all_files(dir=args.data_dir))]
    print(f"{len(graphs)} graphs, {args.restarts} restarts, {workers} workers")

    tasks = [(A, params, args.restarts, args.seed) for A in graphs]
    rows = hc.map_graphs(one_graph, tasks, workers)

    std = np.array([r[0] for r in rows])
    wide = np.array([r[1] for r in rows])
    n = np.array([r[2] for r in rows])

    print(f"\nmean S'   standard {std.mean():.5f}   wide {wide.mean():.5f}   "
          f"delta {wide.mean() - std.mean():+.5f}")
    print(f"wide strictly better on {(wide < std - 1e-12).sum()}/{len(rows)} graphs; "
          f"worse on {(wide > std + 1e-12).sum()}")
    for size in sorted(set(n.tolist())):
        sel = n == size
        print(f"  n={size:3d}  standard {std[sel].mean():.5f}  "
              f"wide {wide[sel].mean():.5f}  delta {wide[sel].mean() - std[sel].mean():+.5f}")


if __name__ == "__main__":
    main()
