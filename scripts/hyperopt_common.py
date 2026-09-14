#!/usr/bin/env python3
"""Shared plumbing for the hyperparameter searches.

Provides three things the per-method ``hyperopt_*.py`` scripts would otherwise
duplicate:

1. A choice of tuning objective (``--metric s`` or ``--metric sprime``). S' is
   available in closed form from the quantities the scripts already compute.

2. Parallelism inside the trial, not across trials. A 32-core node evaluates the
   training graphs of a *single* configuration concurrently and the study stays
   sequential, so TPE observes every finished trial before proposing the next.
   Concurrent trials censor the search by runtime: cheap configurations finish
   first and seed the sampler while expensive ones are still in flight or are
   pruned on a short prefix of the graph set. Measured on a 128-trial BASIN
   search, 90 trials were judged on 3 of the 60 graphs and surviving trials had
   a median embedding dimension of 382 against 1590 among the killed ones.

3. A separate output directory per objective, so retuned parameters cannot
   overwrite the adopted set.
"""

from __future__ import annotations

import argparse
import atexit
import json
import multiprocessing
import os
import pickle
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

# optuna is imported lazily inside build_study/save_best so that the metric
# helpers below can be reused (e.g. by scripts/collect_results.py) in an
# environment without the tuning stack installed.

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Score returned for a permutation with more than n/2 fixed points, when the
#: hard rejection is used instead of the constraint (``--feasibility reject``).
REJECT_SCORE = 1000.0

#: Fixed points allowed before a solution counts as collapsed, as a fraction of
#: n, and the same figure as a per-graph cap. The rejection, the constraint and
#: the search-space cap all share them, so the feasibility treatments differ
#: only in *how* they act, never in what they consider feasible. Defined in
#: ``src.utils.objective`` because evaluation needs them too.
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from src.utils.objective import (  # noqa: E402
    COLLAPSE_FRACTION,
    max_fixed_points,
)

# There is deliberately no collapse tolerance here. A mean over sixty graphs
# cannot see single-graph catastrophic collapse -- F = 48 of 50 on one graph
# contributes 0.46/60 = 0.0077 -- so feasibility is "no training graph
# collapsed", judged on the maximum; see `evaluate_batch`.

#: Trial user attribute carrying the constraint vector. Optuna's
#: ``constraints_func`` is called with the trial after the objective returns, so
#: the objective has to leave the values somewhere the sampler can find them.
CONSTRAINT_ATTR = "constraints"


def temp_range(low: float = 1e-5, high: float = 1e-1):
    """Search bounds for the annealing temperature, overridable per job.

    The annealers accept on dS' ~ 1e-3 rather than on an integer-valued dD, so
    the useful range is three orders of magnitude lower and is searched
    log-scaled. Overridable per job:

        SYM_TEMP_MIN=1e-8 python scripts/hyperopt_sa.py --metric sprime ...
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


def graph_weight(A: np.ndarray, weighting: str = "graph") -> float:
    """Weight one training graph carries in the aggregated objective.

    ``graph``  -- every graph counts once: the macro-average of S'.
    ``pairs``  -- every node pair counts once, w = n(n-1), i.e. the
                  micro-average: total mismatch over total pairs. Weights stay
                  fixed across trials, which the exact S' denominator would not.
    ``nodes``  -- w = n. Between the two.

    Declared on the command line and recorded in search_info.json.
    """
    n = int(A.shape[0])
    if weighting == "graph":
        return 1.0
    if weighting == "nodes":
        return float(n)
    if weighting == "pairs":
        return float(n * (n - 1))
    raise ValueError(
        f"unknown weighting {weighting!r}, expected 'graph', 'nodes' or 'pairs'"
    )


def aggregate(
    values: Sequence[float], graphs: Sequence[np.ndarray], weighting: str = "graph"
) -> float:
    """The trial value: the weighted mean of per-graph objective values.

    ``values`` and ``graphs`` are in the same order, which ``map_graphs``
    guarantees, so the result does not depend on the number of workers or on
    completion order.
    """
    if not len(values):
        return float("nan")
    w = np.array([graph_weight(A, weighting) for A in graphs], dtype=float)
    return float(np.average(np.asarray(values, dtype=float), weights=w))


#: Random permutations averaged to estimate a graph's chance-level S'. 200 is
#: where the standard error of the mean drops below 0.5% of the mean for every
#: training graph, which is an order of magnitude below the differences the
#: search has to resolve.
BASELINE_SAMPLES = 200

#: Per-process cache of chance-level S', keyed by graph content. The worker
#: pool is reused across trials, so each worker pays for a given graph once.
_BASELINE_CACHE: Dict[str, float] = {}


def graph_key(A: np.ndarray) -> str:
    """Content hash of an adjacency matrix, stable across processes."""
    import hashlib

    return hashlib.sha1(np.ascontiguousarray(A, dtype=np.float64).tobytes()).hexdigest()


def random_baseline_sprime(A: np.ndarray, samples: int = BASELINE_SAMPLES) -> float:
    """Expected S' of a uniformly random permutation of this graph.

    The seed is derived from the graph's content hash, so every process gets
    the same number without a shared file or a precomputation step.
    """
    key = graph_key(A)
    cached = _BASELINE_CACHE.get(key)
    if cached is not None:
        return cached

    n = A.shape[0]
    rng = np.random.default_rng(int(key[:16], 16) % (2**63))
    full = n * (n - 1)
    total = 0.0
    for _ in range(samples):
        perm = rng.permutation(n)
        # A[perm][:, perm] is PAP^T for a permutation matrix, at O(n^2) instead
        # of the O(n^3) of two matrix products.
        D = float(np.sum((A - A[perm][:, perm]) ** 2))
        F = int(np.sum(perm == np.arange(n)))
        total += D / (full - F * (F - 1))
    value = total / samples

    _BASELINE_CACHE[key] = value
    return value


def objective_score(A: np.ndarray, P: np.ndarray, metric: str = "sprime") -> float:
    """Value to minimise for one graph, with the hard fixed-point rejection.

    Solutions mapping more than n/2 nodes to themselves are rejected outright,
    so the S- and S'-tuned searches see the same feasible set and differ only in
    how they rank feasible solutions.

    ``sprime_rel`` divides S' by the graph's chance-level S' before averaging
    over graphs. The unweighted mean of raw S' is dominated by the small graphs,
    which are a fifth of the corpus by count and carry the largest absolute S'
    (0.128 at n=20 against 0.089 at n=50); normalising by chance level makes
    every graph contribute the same range.
    """
    m = symmetry_metrics(A, P)
    if m["fixed_points"] > m["n"] / 2:
        return REJECT_SCORE
    if metric == "s":
        return m["S"]
    if metric == "sprime":
        return m["S_prime"]
    if metric == "sprime_rel":
        return m["S_prime"] / random_baseline_sprime(A)
    raise ValueError(
        f"unknown metric {metric!r}, expected 's', 'sprime' or 'sprime_rel'"
    )


def objective_score_from_perm(
    A: np.ndarray, perm: Sequence[int], metric: str = "sprime"
) -> float:
    """``objective_score`` for methods that return a permutation vector."""
    return objective_score(A, perm_to_matrix(perm, A.shape[0]), metric=metric)


# --------------------------------------------------------------------------
# Feasibility: the collapse constraint
# --------------------------------------------------------------------------
#
# With B = A the identity is a global optimum of the unnormalised mismatch, and
# S' does not remove the degeneracy: a near-identity has small D and therefore
# small S' too, so the search can lower its objective by collapsing rather than
# by finding symmetry. In the bias sweep SGTS's mean S' falls monotonically from
# 0.0948 to 0.0677 as `bias_strength` rises from 0 to 1 while max F rises from
# 50 to 98 = n-2; every apparent gain there is the collapse.
#
# Returning REJECT_SCORE for any graph with F > n/2 works but hands TPE a cliff
# with no gradient: a configuration one fixed point over the line scores 1000
# and one under it 0.09, so the surrogate learns where the cliff is and nothing
# about how close a configuration came to it. A constraint gives the same
# information a shape -- `constraints_func` reports how far into the collapse a
# trial went, and among feasible configurations TPE optimises S' undisturbed.


def collapse_violation(fixed_points: int, n: int, D: float = 1.0) -> float:
    """How far one solution is past the collapse threshold, scaled by n.

    Zero when feasible, so a trial's constraint is zero exactly when no graph
    collapsed. Dividing by n makes a violation at n=20 and one at n=100
    comparable before they are averaged, which the raw count would not be.

    ``D == 0`` is exempt, whatever the fixed-point count: an exact automorphism
    is the global optimum and must not be rejected. It is needed -- 6 of the 60
    training graphs carry twin nodes whose transposition is an exact
    automorphism with D = 0 and F = n-2 (scripts/preflight_collapse_criterion.py).

    For a binary A the entries of A - PAP^T are integers, so D is exactly zero
    or bounded away from it and no tolerance is needed.
    """
    if D == 0:
        return 0.0
    return max(0.0, (fixed_points - COLLAPSE_FRACTION * n) / n)


def score_and_violation(
    A: np.ndarray, P: np.ndarray, metric: str = "sprime"
) -> tuple:
    """``(objective value, collapse violation)`` for one graph.

    The value is the true metric even when the solution has collapsed;
    suppressing it with REJECT_SCORE would restore the cliff the constraint
    exists to remove.
    """
    m = symmetry_metrics(A, P)
    if metric == "s":
        value = m["S"]
    elif metric == "sprime":
        value = m["S_prime"]
    elif metric == "sprime_rel":
        value = m["S_prime"] / random_baseline_sprime(A)
    else:
        raise ValueError(
            f"unknown metric {metric!r}, expected 's', 'sprime' or 'sprime_rel'"
        )
    return value, collapse_violation(m["fixed_points"], m["n"], m["D"])


def score_and_violation_from_perm(
    A: np.ndarray, perm: Sequence[int], metric: str = "sprime"
) -> tuple:
    """``score_and_violation`` for methods that return a permutation vector."""
    return score_and_violation(A, perm_to_matrix(perm, A.shape[0]), metric=metric)


def evaluate_batch(
    scores: Sequence[float],
    violations: Sequence[float],
    graphs: Sequence[np.ndarray],
    weighting: str = "graph",
) -> tuple:
    """Aggregate one trial's per-graph results into ``(value, constraints, stats)``.

    ``constraints`` is the pair ``(max violation, mean violation)``. Optuna
    treats a trial as feasible when every element is <= 0, so the max is the
    binding criterion: no training graph collapsed. The mean is zero whenever
    the max is and never binds independently -- it orders infeasible trials by
    how widespread the collapse is, which the max alone cannot (one collapsed
    graph of sixty and thirty of sixty have the same max).

    The mean goes through ``aggregate``, so a ``pairs`` weighting weights it by
    n(n-1); the max is weighting-free by nature.

    ``stats`` carries diagnostics the sampler must not see: currently the number
    of graphs whose returned solution is degenerate.
    """
    value = aggregate(scores, graphs, weighting)
    mean_violation = aggregate(violations, graphs, weighting)
    max_violation = max(violations) if len(violations) else 0.0
    stats = {"n_collapsed": int(sum(1 for v in violations if v > 0.0)),
             "n_graphs": len(violations)}
    return value, (float(max_violation), float(mean_violation)), stats


def fold_results(
    results: Sequence[tuple],
    graphs: Sequence[np.ndarray],
    weighting: str = "graph",
    feasibility: str = "constraint",
) -> tuple:
    """``(value, constraints, stats)`` from per-graph ``(value, violation)``.

    The single place the two feasibility treatments differ. Under
    ``constraint`` the value is the honest metric and infeasibility travels
    separately; under ``reject`` a violating graph is scored REJECT_SCORE.
    """
    scores, violations = [], []
    for value, violation in results:
        violations.append(violation)
        scores.append(
            REJECT_SCORE if feasibility == "reject" and violation > 0 else value
        )
    return evaluate_batch(scores, violations, graphs, weighting)


def record_constraint(trial, constraint, stats: Optional[dict] = None) -> None:
    """Leave a trial's constraint vector where ``constraints_func`` can read it.

    Called before every prune check as well as at the end, so a pruned trial
    carries the constraint of the batches it saw. Batches accumulate, so the
    recorded maximum is monotone in the number seen and a pruned trial's value
    is a lower bound.

    ``stats`` goes into separate attributes, never into the constraint vector.
    """
    if isinstance(constraint, (int, float)):
        constraint = (constraint,)
    trial.set_user_attr(CONSTRAINT_ATTR, [float(c) for c in constraint])
    for key, value in (stats or {}).items():
        trial.set_user_attr(key, value)


def constraints_func(trial) -> Sequence[float]:
    """The ``constraints_func`` handed to the sampler.

    A trial that never recorded one -- one that failed before its first batch
    finished -- is reported feasible, so the sampler does not avoid a region for
    a reason unrelated to fixed points.
    """
    return trial.user_attrs.get(CONSTRAINT_ATTR, (0.0, 0.0))


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def get_all_files(
    dir: str = "data/training/",
    specific_type: Optional[str] = None,
    node_size: Optional[int] = None,
) -> list:
    """Every graph pickle under ``dir``, optionally filtered by type and size."""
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


def load_graphs(dir: str = "data/training/") -> List[np.ndarray]:
    """Every training adjacency matrix, in the order the searches enumerate.

    Loaded once per process rather than once per trial.
    """
    return [A for _, _, A in iter_graphs(get_all_files(dir=dir))]


def load_graph_batches(
    dir: str = "data/training/", n_batches: int = 2
) -> List[List[np.ndarray]]:
    """The training graphs split into stratified batches for pruning.

    A trial evaluates one batch at a time, reports the mean over everything
    seen so far, and may be pruned between batches. Two constraints:

    * Each batch spans every graph family. The enumeration order is grouped by
      pickle file, so a prefix of it is one type at one size; graphs are dealt
      round-robin across batches within each family so every batch is a
      balanced sample of type x size x density.
    * A batch is at least as wide as the worker pool: with 60 graphs, 32 cores
      and two batches each wave keeps 30 of 32 workers busy.

    Order within a batch is deterministic, so a trial value does not depend on
    the number of workers.
    """
    entries = list(iter_graphs(get_all_files(dir=dir)))
    batches: List[List[np.ndarray]] = [[] for _ in range(max(1, n_batches))]

    families: Dict[str, List[np.ndarray]] = {}
    for path, _, A in entries:
        families.setdefault(os.path.basename(path), []).append(A)

    # One running counter across families rather than one per family, so the
    # remainder of an odd-sized family lands in a different batch each time and
    # the batches stay balanced in size.
    i = 0
    for _, mats in families.items():
        for A in mats:
            batches[i % len(batches)].append(A)
            i += 1

    return [b for b in batches if b]


# --------------------------------------------------------------------------
# Graph-level parallelism
# --------------------------------------------------------------------------


def _init_worker():
    """Keep each graph worker single-threaded.

    ``pbs/env.sh`` covers BLAS via ``OMP_NUM_THREADS``, but torch caches its own
    thread count at import time and reads it only through the OMP variable on
    some builds.
    """
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # torch not installed for this method
        pass


def start_method() -> str:
    """Multiprocessing start method for the graph workers.

    ``spawn``, not ``fork``: forking a process whose autograd engine has already
    started its threads fails on torch 2.9 with

        RuntimeError: Unable to handle autograd's threading in combination
        with fork-based multiprocessing

    and deadlocks intermittently where it does not raise. Every ``eval_fn``
    below takes its whole configuration as arguments, so a clean interpreter
    per worker is safe. Overridable for diagnosis:

        SYM_MP_START=forkserver python scripts/hyperopt_basin.py ...
    """
    requested = os.environ.get("SYM_MP_START", "spawn")
    available = multiprocessing.get_all_start_methods()
    if requested not in available:
        print(f"start method {requested!r} unavailable, using {available[0]!r}")
        return available[0]
    return requested


#: One pool for the whole study, keyed by (start method, size). Under ``spawn``
#: each worker pays a fresh ``import torch`` -- about a second -- so a pool per
#: batch would spend more on process startup than on optimisation. Workers are
#: stateless, so reuse across trials leaks nothing between them.
_POOL = None
_POOL_KEY = None


def get_pool(n_workers: int):
    """The shared worker pool, created on first use."""
    global _POOL, _POOL_KEY
    key = (start_method(), n_workers)
    if _POOL is not None and _POOL_KEY == key:
        return _POOL

    close_pool()
    ctx = multiprocessing.get_context(key[0])
    _POOL = ctx.Pool(processes=n_workers, initializer=_init_worker)
    _POOL_KEY = key
    return _POOL


def close_pool():
    """Shut the shared pool down; safe to call when there is none."""
    global _POOL, _POOL_KEY
    if _POOL is not None:
        _POOL.close()
        _POOL.join()
    _POOL = None
    _POOL_KEY = None


# Left alive, the pool is torn down by the interpreter instead of by us, and
# Pool.__del__ raises `AttributeError: 'NoneType' object has no attribute
# 'dumps'` after the search has already printed its results, followed by a
# leaked-semaphore warning. Harmless, but it makes a clean run look failed.
atexit.register(close_pool)


def map_graphs(
    eval_fn: Callable,
    tasks: Sequence[tuple],
    n_workers: int,
) -> List[float]:
    """Evaluate one configuration on every graph in ``tasks``, in parallel.

    Args:
        eval_fn: module-level function taking the elements of one ``tasks``
            entry and returning that graph's objective value. Must be pure --
            no reliance on globals set at import or in ``__main__``, since a
            spawned worker inherits neither.
        tasks: one argument tuple per graph.
        n_workers: processes to use. 1 evaluates in-process, which is the
            reference path the parallel one is checked against.

    Returns:
        Values in ``tasks`` order, so the mean is independent of completion
        order and a trial value does not depend on the number of workers.
    """
    if n_workers <= 1 or len(tasks) <= 1:
        return [eval_fn(*task) for task in tasks]

    # chunksize=1 because per-graph cost varies by an order of magnitude with n;
    # a larger chunk would leave workers idle at the tail of a batch.
    # Pool sized by n_workers, not by len(tasks): batches can differ in size by
    # one, and keying the pool on task count would rebuild it every batch.
    return list(get_pool(n_workers).starmap(eval_fn, tasks, chunksize=1))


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
    graph_workers: int
    pruner: str
    prune_batches: int
    weighting: str
    feasibility: str


def parse_args(method: str, default_trials: int = 500, default_seed: int = 42):
    """Standard CLI for every hyperopt script."""
    p = argparse.ArgumentParser(
        description=f"Hyperparameter search for {method}",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--metric",
        choices=["s", "sprime", "sprime_rel"],
        default="sprime",
        help="tuning objective: raw symmetry score S, fixed-point-normalised "
        "S', or S' divided by the graph's chance-level S' (size-balanced)",
    )
    p.add_argument(
        "--weighting",
        choices=["graph", "nodes", "pairs"],
        default="graph",
        help="how per-graph objective values are averaged into the trial "
        "value: one vote per graph, per node, or per node pair "
        "(the micro-average of the reported metric)",
    )
    p.add_argument(
        "--feasibility",
        choices=["constraint", "reject"],
        default="constraint",
        help="how the fixed-point collapse is kept out of the search: a TPE "
        "constraint the sampler models (adopted), or hard rejection, which "
        "scores a collapsed solution REJECT_SCORE",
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
        help="concurrent Optuna trials in this process. Leave at 1: concurrent "
        "trials censor the sampler by runtime (see module docstring). Use "
        "--graph-workers to spend cores instead.",
    )
    p.add_argument(
        "--graph-workers",
        type=int,
        default=0,
        help="processes evaluating the training graphs of one trial in "
        "parallel. 0 means available_cores(), 1 means evaluate in-process.",
    )
    p.add_argument(
        "--pruner",
        choices=["none", "hyperband", "median"],
        default="median",
        help="trial pruner, applied between stratified batches. Median rather "
        "than Hyperband: with a handful of batches Hyperband's resource ladder "
        "(1, 3, 9, ...) degenerates to a single rung.",
    )
    p.add_argument(
        "--prune-batches",
        type=int,
        default=2,
        help="batches the training graphs are split into. Each is evaluated in "
        "parallel and pruning is checked between them, so this is the "
        "granularity of pruning. Keep batches at least as wide as "
        "--graph-workers or cores sit idle.",
    )
    args = p.parse_args()

    graph_workers = args.graph_workers
    if graph_workers <= 0:
        from src.utils.cluster import available_cores

        graph_workers = available_cores()

    # The adopted objective writes to the bare hyperparameters/{method}_hyperopt/,
    # which a runner loads when SYM_PARAMS_SUFFIX is unset; a variant metric,
    # weighting or feasibility treatment gets a suffixed directory and can never
    # overwrite it. pbs/hyperopt.pbs applies the same mapping.
    suffix = {"sprime": "", "s": "_s", "sprime_rel": "_rel"}[args.metric]
    if args.weighting != "graph":
        suffix += f"_{args.weighting}"
    if args.feasibility != "constraint":
        suffix += f"_{args.feasibility}"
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
        graph_workers=graph_workers,
        pruner=args.pruner,
        prune_batches=args.prune_batches,
        weighting=args.weighting,
        feasibility=args.feasibility,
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


def build_pruner(name: str):
    """The pruner named by ``--pruner``; ``none`` disables pruning."""
    import optuna

    if name == "none":
        return optuna.pruners.NopPruner()
    if name == "hyperband":
        return optuna.pruners.HyperbandPruner()
    if name == "median":
        return optuna.pruners.MedianPruner()
    raise ValueError(f"unknown pruner {name!r}")


def build_study(cfg: HyperoptConfig):
    """Create or attach to the study described by ``cfg``.

    The sampler seed is ``cfg.seed`` exactly, so a search is reproducible from
    its seed alone. It is offset only when an explicit worker id is present
    (``OPTUNA_WORKER_ID`` or ``PBS_ARRAY_INDEX``), which several processes
    sharing one study need so they do not propose the same points.
    """
    import optuna

    worker = os.environ.get("PBS_ARRAY_INDEX") or os.environ.get("OPTUNA_WORKER_ID")
    offset = int(worker) % 100000 if worker and worker.isdigit() else 0

    # Constrained TPE keeps the pruner -- Optuna's pruners are single-objective
    # only (`trial.report` raises NotImplementedError on a multi-objective
    # study), so expressing the collapse as a second objective would cost the
    # 58-66% of trials the median pruner kills.
    sampler_kwargs = {"seed": cfg.seed + offset}
    if cfg.feasibility == "constraint":
        sampler_kwargs["constraints_func"] = constraints_func

    return optuna.create_study(
        study_name=cfg.study_name,
        storage=build_storage(cfg.storage),
        direction="minimize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(**sampler_kwargs),
        pruner=build_pruner(cfg.pruner),
    )


def remaining_trials(cfg, study) -> int:
    """Trials still owed on ``cfg.trials`` read as a *total*, not an increment.

    ``study.optimize(n_trials=k)`` runs ``k`` trials in this process, so a search
    resumed from its journal after a walltime kill would run the full budget
    again; the budget is therefore a target, not an increment.

    Consumed means COMPLETE, PRUNED or FAIL, matching Optuna's own ``n_trials``
    accounting. Trials left RUNNING by a killed job are ignored -- they will
    never finish, and counting them would shrink the budget.

    Returns 0 when the target is already met.
    """
    consumed = sum(
        1 for t in study.trials
        if t.state.name in ("COMPLETE", "PRUNED", "FAIL")
    )
    return max(0, cfg.trials - consumed)


def _constraint_vector(trial) -> Sequence[float]:
    return trial.user_attrs.get(CONSTRAINT_ATTR, (0.0, 0.0))


def violation_of(trial) -> float:
    """The trial's worst per-graph collapse violation; 0.0 if never recorded.

    Element 0 of the constraint vector is the maximum over training graphs and
    is the binding criterion. Read from the user attributes rather than Optuna's
    ``system_attrs`` copy, so it is available whether or not a
    ``constraints_func`` was registered.
    """
    return max(0.0, float(_constraint_vector(trial)[0]))


def mean_violation_of(trial) -> float:
    """Element 1: the weighted mean violation, or the max when it is absent.

    Absent only for journals written before the vector became a pair.
    """
    c = _constraint_vector(trial)
    return max(0.0, float(c[1] if len(c) > 1 else c[0]))


def n_collapsed_of(trial) -> int:
    """Graphs whose returned solution was degenerate; ``-1`` when unrecorded."""
    return int(trial.user_attrs.get("n_collapsed", -1))


def is_feasible(trial) -> bool:
    """Whether a finished trial satisfied the collapse constraint.

    Judged against zero, on the maximum: feasible means no training graph
    collapsed. There is no tolerance.
    """
    return violation_of(trial) <= 0.0


def _violation_quantiles(study) -> dict:
    """Deciles of the worst-graph collapse violation over completed trials."""
    v = sorted(violation_of(t) for t in study.trials
               if t.state.name == "COMPLETE")
    if not v:
        return {}
    return {f"q{int(q * 100)}": v[min(len(v) - 1, int(q * len(v)))]
            for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)}


def best_feasible_trial(study, feasibility: str = "constraint"):
    """The trial ``save_best`` should pickle.

    ``study.best_trial`` is constraint-aware in Optuna 4.9, but only when a
    ``constraints_func`` is registered on the sampler, and it raises
    ``ValueError`` when no completed trial is feasible -- a plausible outcome
    here. The selection is made locally so the caller can report that failure
    and record the count of feasible trials alongside the winner.
    """
    if feasibility != "constraint":
        return study.best_trial, True

    complete = [t for t in study.trials if t.state.name == "COMPLETE"]
    feasible = [t for t in complete if is_feasible(t)]
    if feasible:
        # Ties break on the lowest trial number so the selection is a function
        # of the journal alone and not of the order Optuna happens to return.
        return min(feasible, key=lambda t: (t.value, t.number)), True
    if not complete:
        raise ValueError("No completed trials to select from.")
    # Not study.best_trial: with nothing feasible it raises, and the lowest S'
    # among infeasible trials is the most collapsed configuration visited.
    # The salvage order is fixed in advance (docs/selection_protocol.md s5):
    # how many graphs collapsed, then how badly the worst one did, then score.
    return min(complete, key=lambda t: (n_collapsed_of(t), violation_of(t),
                                        t.value, t.number)), False


def save_best(cfg: HyperoptConfig, study, notes: str = "") -> str:
    """Write best_params.pkl plus a human-readable record of the search."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    best, feasible = best_feasible_trial(study, cfg.feasibility)
    if not feasible:
        print("WARNING: no completed trial satisfied the collapse constraint; "
              "falling back to the unconstrained best. The pickled "
              "configuration collapses onto fixed points and the method should "
              "be reported as unable to stay out of that regime.")

    # A conditional search space only reports the parameters the winning trial
    # sampled, so `study.best_params` omits every weight behind an unselected
    # boolean and cannot be replayed. An objective that resolves its gates into
    # a complete configuration records it under `resolved_params`.
    resolved = best.user_attrs.get("resolved_params", best.params)

    params_path = os.path.join(cfg.output_dir, "best_params.pkl")
    with open(params_path, "wb") as fh:
        pickle.dump(resolved, fh)

    # A json sidecar so the tuning objective is recoverable from the artefact.
    with open(os.path.join(cfg.output_dir, "search_info.json"), "w") as fh:
        json.dump(
            {
                "method": cfg.method,
                "metric": cfg.metric,
                "weighting": cfg.weighting,
                "feasibility": cfg.feasibility,
                "study_name": cfg.study_name,
                "best_value": best.value,
                "best_params": best.params,
                "resolved_params": resolved,
                "best_constraint": list(_constraint_vector(best)),
                "best_is_feasible": feasible,
                # How many training graphs the adopted configuration collapses,
                # and how badly the worst one does.
                "best_n_collapsed": n_collapsed_of(best),
                "best_max_violation": violation_of(best),
                "collapse_fraction": COLLAPSE_FRACTION,
                "n_trials_feasible": len(
                    [t for t in study.trials
                     if t.state.name == "COMPLETE" and is_feasible(t)]
                ),
                # What the search would have returned with no feasibility
                # filter, i.e. how much the constraint changed the outcome.
                "unconstrained_best_value": min(
                    (t.value for t in study.trials
                     if t.state.name == "COMPLETE" and t.value is not None),
                    default=None,
                ),
                # Distribution of the collapse violation over the search, which
                # says whether an empty feasible set means "always badly
                # collapsed" or "one graph over the line on every trial".
                "constraint_quantiles": _violation_quantiles(study),
                "n_trials_total": len(study.trials),
                "n_trials_complete": len(
                    [t for t in study.trials if t.state.name == "COMPLETE"]
                ),
                "n_trials_pruned": len(
                    [t for t in study.trials if t.state.name == "PRUNED"]
                ),
                "seed": cfg.seed,
                "data_dir": cfg.data_dir,
                # These change what the search sees, not just how fast it runs.
                "pruner": cfg.pruner,
                "prune_batches": cfg.prune_batches,
                "graph_workers": cfg.graph_workers,
                "concurrent_trials": cfg.n_jobs,
            },
            fh,
            indent=2,
        )

    with open(os.path.join(cfg.output_dir, "README.md"), "w") as fh:
        fh.write(f"# {cfg.method} hyperparameter search\n\n")
        fh.write(f"- Tuning objective: {cfg.metric}\n")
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

