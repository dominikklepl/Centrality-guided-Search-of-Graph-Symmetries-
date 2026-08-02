#!/usr/bin/env python3
"""Does centrality guidance help BASIN, once the term is scaled correctly?

BASIN carried a centrality term that nothing ever passed, and an earlier attempt
to switch it on reportedly made results worse. That verdict is not usable,
because the term it tested could not have worked: an unnormalised ``O(n)`` sum
added to a normalised symmetry loss of ~0.1-0.3, with the weight silently dropped
on the one-dimensional branch. Guidance up to a thousand times the objective is a
finding about the scaling, not about guidance.

``src/basin/opt.py`` now uses the same similarity matrix as every other guided
arm, mean-normalised and divided by n, so the weight is dimensionless and spans
off to dominant across its range. This script re-runs the question: BASIN's tuned
configuration held fixed, the weight swept from 0 upward against each centrality
measure, on the training graphs.

It is deliberately a sweep and not a 500-trial search. The question is whether
guidance moves BASIN at all; only a positive answer justifies spending a search
budget on an SGBASIN arm, and a negative one is reported as the null result it
is.

    python scripts/basin_guidance_ab.py --workers 32 --out results/basin_guidance_ab.csv
"""
import argparse
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "scripts"))

import hyperopt_common as hc  # noqa: E402

# The weight is dimensionless by construction, so the same grid is meaningful at
# every n. 0 is the unguided arm and must reproduce the plain results exactly.
WEIGHTS = (0.0, 0.03, 0.1, 0.3, 1.0, 3.0)
CENTRALITIES = ("eigenvector", "betweenness", "degree", "clustering")


def resolve_m(params):
    """``m`` under either key convention.

    A V2 search pickle carries the resolved ``m``; a V1 archive carries only the
    raw Optuna keys ``m_float`` / ``m_int`` alongside ``m_is_ratio``. ``run_basin``
    makes the same fallback, and this sweep has to read whichever pickle the
    tuned configuration happens to live in.
    """
    if "m" in params:
        return params["m"] if params.get("m_is_ratio", True) else int(params["m"])
    if params.get("m_is_ratio", True):
        return params.get("m_float", 10)
    return int(params.get("m_int", 10))


def evaluate_graph(A, params, weight, centrality_type, metric, seed):
    """One graph, one cell of the sweep. Pure, so it is safe under any start method."""
    import torch

    from src.basin.opt import BASIN, multi_restart
    from src.utils.objective import centrality_similarity

    optimiser = BASIN(
        A=A,
        m=resolve_m(params),
        gamma=params["gamma"],
        learning_rate=params["learning_rate"],
        fixed_point_penalty_weight=params["fixed_point_penalty_weight"],
        beta=params["beta"],
        scheduler_factor=params.get("scheduler_factor"),
        scheduler_patience=params.get("scheduler_patience", 10),
        lambda_l2=params["lambda_l2"],
        lambda_ortho=params.get("lambda_ortho", 0.0),
        ortho_form=params.get("ortho_form", "column"),
        init_method=params["init_method"],
        max_iter=int(params.get("max_iter", 1000)),
        centrality_loss_weight=weight,
        use_GPU=False,
        seed=seed,
    )

    M = None
    if weight > 0.0:
        M_np = centrality_similarity(
            A,
            centrality_type=centrality_type,
            division_constant=params["centrality_division_constant"],
        )
        # Mean-normalised, as _compute_loss documents: the division constant then
        # sets the shape of the guidance and the weight sets its size.
        M = torch.tensor(M_np / M_np.mean(), dtype=torch.float32)

    P, _, _ = multi_restart(
        optimizer=optimiser,
        num_restarts=int(params.get("n_runs", 1)),
        centrality_matrix=M,
        seed=seed,
        verbose=False,
    )
    score, violation = hc.score_and_violation(A, P, metric=metric)
    return score, violation, int(round(float(np.trace(P))))


def write_rows(path, rows):
    """The sweep so far, as CSV."""
    import csv

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="hyperparameters/basin_hyperopt/best_params.pkl",
                    help="the tuned plain-BASIN configuration, held fixed")
    ap.add_argument("--data", default="data/training/")
    ap.add_argument("--metric", default="sprime")
    ap.add_argument("--division-constant", type=float, default=1.0,
                    help="shape of the similarity matrix; the weight sets its size")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default="results/basin_guidance_ab.csv")
    cfg = ap.parse_args()

    import pickle

    from src.utils.cluster import available_cores

    workers = cfg.workers or available_cores()
    with open(cfg.params, "rb") as fh:
        params = pickle.load(fh)
    params.setdefault("centrality_division_constant", cfg.division_constant)
    graphs = hc.load_graphs(dir=cfg.data)
    print(f"{len(graphs)} graphs from {cfg.data}, {workers} workers")
    print(f"base configuration: {params}")

    rows = []
    # The unguided cell is centrality-independent, so it is run once rather than
    # four times -- and its value is the reference every other cell is read
    # against.
    cells = [(0.0, "none")] + [(w, c) for c in CENTRALITIES for w in WEIGHTS if w > 0]
    for weight, centrality in cells:
        tasks = [(A, params, weight, centrality, cfg.metric, cfg.seed) for A in graphs]
        res = hc.map_graphs(evaluate_graph, tasks, workers)
        scores = np.array([r[0] for r in res])
        viol = np.array([r[1] for r in res])
        fps = np.array([r[2] for r in res])
        rows.append({
            "centrality": centrality, "weight": weight,
            "mean_sprime": float(scores.mean()),
            "median_sprime": float(np.median(scores)),
            "n_collapsed": int((viol > 0).sum()),
            "max_violation": float(viol.max()),
            "mean_fixed_points": float(fps.mean()),
        })
        r = rows[-1]
        print(f"  {centrality:12s} w={weight:<5g} mean S'={r['mean_sprime']:.5f}  "
              f"collapsed {r['n_collapsed']}/{len(graphs)}  "
              f"mean F={r['mean_fixed_points']:.1f}")
        # Rewritten after every cell, not once at the end: a cell is a full pass
        # over the training set, and a walltime kill 20 cells in would otherwise
        # leave nothing on disk.
        write_rows(cfg.out, rows)

    print(f"\nwrote {cfg.out}")

    base = rows[0]["mean_sprime"]
    best = min(rows[1:], key=lambda r: r["mean_sprime"])
    delta = 100.0 * (base - best["mean_sprime"]) / base
    print(f"unguided {base:.5f}; best guided {best['mean_sprime']:.5f} "
          f"({best['centrality']}, w={best['weight']}) -- {delta:+.1f}%")


if __name__ == "__main__":
    main()
