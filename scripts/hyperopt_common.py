#!/usr/bin/env python3
"""Shared plumbing for the hyperparameter searches.

Added for the V2 revision. Provides three things the per-method
``hyperopt_*.py`` scripts previously duplicated or lacked:

1. **A choice of tuning objective** (``--metric s`` or ``--metric sprime``).
   V1 tuned every method against the raw symmetry score S, while the paper
   reports the fixed-point-normalised S'. Reviewer 1 asked for the two to
   agree, so the objective is now selectable and S' is available in closed
   form from the same quantities the scripts already compute.

2. **Multi-process Optuna**, so one 32-core node runs 32 workers against a
   shared journal file instead of 500 trials in series.

3. **A separate output directory per objective**, so retuned parameters land
   in ``hyperparameters/{method}_hyperopt_sprime/`` and the V1 files under
   ``hyperparameters/{method}_hyperopt/`` stay byte-identical.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

# optuna is imported lazily inside build_study/save_best so that the metric
# helpers below can be reused (e.g. by scripts/collect_results.py) in an
# environment without the tuning stack installed.

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Score returned for a permutation with more than n/2 fixed points. Kept at
#: the V1 value so that S-tuned and S'-tuned runs reject the same solutions.
REJECT_SCORE = 1000.0


def temp_range(low: float = 1e-5, high: float = 1e-1):
    """Search bounds for the annealing temperature, overridable per job.

    The corrected annealers accept on dS' ~ 1e-3 rather than on the
    integer-valued dD of the submitted code, so the useful range moved by
    about three orders of magnitude and is searched log-scaled. The first
    S'-tuned SA search put its optimum at 2.84e-5, within 3x of the 1e-5 floor,
    which is close enough that a truncated optimum cannot be ruled out from the
    search alone. Rather than widen the range for everyone and lose comparability
    with the searches already run, the bounds are overridable:

        SYM_TEMP_MIN=1e-8 python scripts/hyperopt_sa.py --metric sprime ...

    Defaults reproduce the searches whose parameters are in
    ``hyperparameters/*_hyperopt_sprime/``.
    """

    def _get(name, fallback):
        raw = os.environ.get(name, "")
        try:
            value = float(raw)
        except ValueError:
            return fallback
        return value if value > 0 else fallback

    return _get("SYM_TEMP_MIN", low), _get("SYM_TEMP_MAX", high)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def perm_to_matrix(perm: Sequence[int], n: Optional[int] = None) -> np.ndarray:
    """Build the permutation matrix P with P[i, perm[i]] = 1."""
    n = len(perm) if n is None else n
    P = np.zeros((n, n))
    for i, p in enumerate(perm):
        P[i, int(p)] = 1
    return P


def symmetry_metrics(A: np.ndarray, P: np.ndarray) -> Dict[str, float]:
    """All three symmetry quantities for one adjacency matrix and permutation.

    ``D`` is the unnormalised mismatch. For a binary A the entries of
    A - PAP^T lie in {0, +-1}, so the squared Frobenius norm equals the L1
    norm of Eq. (s_value) in the manuscript.

    ``S``  = D / (n(n-1))                     -- raw symmetry score
    ``S'`` = D / (n(n-1) - F(F-1))            -- fixed-point-normalised score

    so S' = S * n(n-1) / (n(n-1) - F(F-1)).
    """
    n = A.shape[0]
    PAP = P @ A @ P.T
    D = float(np.linalg.norm(A - PAP, ord="fro") ** 2)
    fixed_points = int(np.sum(np.diag(P)))

    denom_s = n * (n - 1)
    denom_sprime = denom_s - fixed_points * (fixed_points - 1)

    return {
        "D": D,
        "S": D / denom_s,
        # denom_sprime <= 0 only when F == n (identity); such solutions are
        # rejected below anyway, so report the sentinel rather than divide.
        "S_prime": D / denom_sprime if denom_sprime > 0 else REJECT_SCORE,
        "fixed_points": fixed_points,
        "n": n,
    }


def objective_score(A: np.ndarray, P: np.ndarray, metric: str = "s") -> float:
    """Value to minimise for one graph, with the V1 fixed-point rejection.

    Solutions mapping more than n/2 nodes to themselves are rejected outright,
    as in V1. S' penalises fixed points smoothly on top of that, but the hard
    cutoff is retained so the S- and S'-tuned searches see the same feasible
    set and differ only in how they rank feasible solutions.
    """
    m = symmetry_metrics(A, P)
    if m["fixed_points"] > m["n"] / 2:
        return REJECT_SCORE
    if metric == "s":
        return m["S"]
    if metric == "sprime":
        return m["S_prime"]
    raise ValueError(f"unknown metric {metric!r}, expected 's' or 'sprime'")


def objective_score_from_perm(
    A: np.ndarray, perm: Sequence[int], metric: str = "s"
) -> float:
    """``objective_score`` for methods that return a permutation vector."""
    return objective_score(A, perm_to_matrix(perm, A.shape[0]), metric=metric)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def get_all_files(
    dir: str = "data/training/",
    specific_type: Optional[str] = None,
    node_size: Optional[int] = None,
) -> list:
    """Every graph pickle under ``dir``, optionally filtered by type and size.

    Consolidates the four near-identical copies of this function that lived in
    the per-method hyperopt scripts.
    """
    root = os.path.join(PROJECT_ROOT, dir)
    subdirs = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]

    if specific_type is not None:
        if specific_type not in subdirs:
            print(f"Warning: graph type '{specific_type}' not found in {dir}")
            return []
        subdirs = [specific_type]

    files = []
    for subdir in sorted(subdirs):
        subdir_path = os.path.join(root, subdir)
        pickles = sorted(
            f
            for f in os.listdir(subdir_path)
            if f.endswith(".p") and not f.endswith("_allInfo.p")
        )
        for pickle_file in pickles:
            if node_size is not None and f"nNodes{node_size}" not in pickle_file:
                continue
            files.append(os.path.join(subdir_path, pickle_file))
    return files


def iter_graphs(files: Sequence[str]):
    """Yield every adjacency matrix in ``files``, in a deterministic order."""
    for path in files:
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        for key in sorted(data.keys()):
            yield path, key, data[key]


# --------------------------------------------------------------------------
# CLI and study construction
# --------------------------------------------------------------------------


@dataclass
class HyperoptConfig:
    method: str
    metric: str
    trials: int
    seed: int
    storage: Optional[str]
    study_name: str
    output_dir: str
    n_jobs: int
    data_dir: str


def parse_args(method: str, default_trials: int = 500, default_seed: int = 42):
    """Standard CLI for every hyperopt script."""
    p = argparse.ArgumentParser(
        description=f"Hyperparameter search for {method}",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--metric",
        choices=["s", "sprime"],
        default="s",
        help="tuning objective: raw symmetry score S, or fixed-point-normalised S'",
    )
    p.add_argument("--trials", type=int, default=default_trials)
    p.add_argument("--seed", type=int, default=default_seed)
    p.add_argument(
        "--storage",
        default=None,
        help="Optuna storage URL, e.g. a shared journal file for multi-process "
        "search. Pass a bare path to get a JournalFileBackend.",
    )
    p.add_argument("--study-name", default=None)
    p.add_argument(
        "--out-dir",
        default=None,
        help="where best_params.pkl is written; defaults to "
        "hyperparameters/{method}_hyperopt[_sprime]",
    )
    p.add_argument("--data-dir", default="data/training/")
    p.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Optuna threads within this process. Prefer several processes "
        "sharing --storage instead; numpy/torch already use several cores.",
    )
    args = p.parse_args()

    suffix = "" if args.metric == "s" else "_sprime"
    out_dir = args.out_dir or os.path.join(
        PROJECT_ROOT, "hyperparameters", f"{method}_hyperopt{suffix}"
    )
    study_name = args.study_name or f"{method}_optimization{suffix}"

    return HyperoptConfig(
        method=method,
        metric=args.metric,
        trials=args.trials,
        seed=args.seed,
        storage=args.storage,
        study_name=study_name,
        output_dir=out_dir,
        n_jobs=args.n_jobs,
        data_dir=args.data_dir,
    )


def build_storage(storage: Optional[str]):
    """Turn ``--storage`` into an Optuna storage object.

    A bare filesystem path becomes a ``JournalFileBackend``, which is safe for
    many processes on the same shared filesystem (file locking) and much less
    fragile than SQLite over NFS. Anything containing '://' is passed through
    as an RDB URL.
    """
    if storage is None:
        return None
    if "://" in storage:
        return storage
    os.makedirs(os.path.dirname(os.path.abspath(storage)) or ".", exist_ok=True)
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    return JournalStorage(JournalFileBackend(storage))


def build_study(cfg: HyperoptConfig):
    """Create or attach to the study described by ``cfg``.

    The TPE sampler is seeded per worker: with several processes sharing one
    study, identical seeds would make every worker propose the same points.
    ``PYTHONHASHSEED``-independent offset comes from the PBS array index when
    present, else the process id.
    """
    import optuna

    worker = os.environ.get("PBS_ARRAY_INDEX") or os.environ.get(
        "OPTUNA_WORKER_ID", str(os.getpid())
    )
    sampler_seed = cfg.seed + (int(worker) % 100000 if str(worker).isdigit() else 0)

    return optuna.create_study(
        study_name=cfg.study_name,
        storage=build_storage(cfg.storage),
        direction="minimize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=sampler_seed),
        pruner=optuna.pruners.HyperbandPruner(),
    )


def save_best(cfg: HyperoptConfig, study, notes: str = "") -> str:
    """Write best_params.pkl plus a human-readable record of the search."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    best = study.best_trial

    params_path = os.path.join(cfg.output_dir, "best_params.pkl")
    with open(params_path, "wb") as fh:
        pickle.dump(study.best_params, fh)

    # A json sidecar so the tuning objective is recoverable from the artefact
    # itself -- the V1 pickles do not record which metric produced them.
    with open(os.path.join(cfg.output_dir, "search_info.json"), "w") as fh:
        json.dump(
            {
                "method": cfg.method,
                "metric": cfg.metric,
                "study_name": cfg.study_name,
                "best_value": best.value,
                "best_params": study.best_params,
                "n_trials_total": len(study.trials),
                "n_trials_complete": len(
                    [t for t in study.trials if t.state.name == "COMPLETE"]
                ),
                "seed": cfg.seed,
                "data_dir": cfg.data_dir,
            },
            fh,
            indent=2,
        )

    with open(os.path.join(cfg.output_dir, "README.md"), "w") as fh:
        fh.write(f"# {cfg.method} hyperparameter search\n\n")
        fh.write(f"- Tuning objective: **{cfg.metric}**\n")
        fh.write(f"- Best value: {best.value}\n")
        fh.write(f"- Trials: {len(study.trials)}\n")
        fh.write(f"- Training data: `{cfg.data_dir}`\n\n")
        fh.write("## Best parameters\n\n")
        for key, value in best.params.items():
            fh.write(f"- {key}: {value}\n")
        if notes:
            fh.write(f"\n{notes}\n")

    print(f"Best value ({cfg.metric}): {best.value}")
    for key, value in best.params.items():
        print(f"  {key}: {value}")
    print(f"Best parameters saved to '{params_path}'")
    return params_path

