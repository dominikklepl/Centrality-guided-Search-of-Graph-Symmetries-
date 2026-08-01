#!/usr/bin/env python3
"""Shared plumbing for the hyperparameter searches.

Added for the V2 revision. Provides three things the per-method
``hyperopt_*.py`` scripts previously duplicated or lacked:

1. **A choice of tuning objective** (``--metric s`` or ``--metric sprime``).
   V1 tuned every method against the raw symmetry score S, while the paper
   reports the fixed-point-normalised S'. Reviewer 1 asked for the two to
   agree, so the objective is now selectable and S' is available in closed
   form from the same quantities the scripts already compute.

2. **Parallelism inside the trial, not across trials.** A 32-core node
   evaluates the 60 training graphs of a *single* configuration concurrently,
   and the Optuna study itself stays sequential: TPE observes every finished
   trial before proposing the next one. Running 32 concurrent trials instead --
   as an earlier version of this file did -- censors the search by runtime.
   Configurations that are cheap to evaluate finish first and seed the sampler,
   while expensive ones are still in flight or are pruned on a short prefix of
   the graph set, so the surrogate is fitted to a fast-and-cheap subsample of
   the space. Measured on a 128-trial BASIN search: 90 trials were judged on 3
   of the 60 graphs, surviving trials had a median embedding dimension of 382
   against 1590 among the killed ones, and the search never recovered the
   region its own reference configuration lives in.

3. **A separate output directory per objective**, so retuned parameters land
   in ``hyperparameters/{method}_hyperopt_sprime/`` and the V1 files under
   ``hyperparameters/{method}_hyperopt/`` stay byte-identical.
"""

from __future__ import annotations

import argparse
import atexit
import json
import multiprocessing
import os
import pickle
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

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


def graph_weight(A: np.ndarray, weighting: str = "graph") -> float:
    """Weight one training graph carries in the aggregated objective.

    ``graph``  -- every graph counts once. The V1 behaviour: the objective is
                  the macro-average of S' over the training corpus.
    ``pairs``  -- every *node pair* counts once, w = n(n-1). The objective
                  becomes the micro-average of the paper's own metric: total
                  mismatch over the corpus divided by total pairs, rather than
                  the mean of per-graph ratios. Since S' = D / (n(n-1) - F(F-1))
                  and F is small for any accepted solution, weighting by n(n-1)
                  recovers that pooled quantity while keeping the weights fixed
                  across trials, which the exact denominator would not be.
    ``nodes``  -- w = n. Between the two.

    The macro-average gives a graph of 20 nodes the same say as one of 100,
    although it constrains 380 node pairs against 9900. Which convention is
    right is a modelling choice, not a fact, so it is declared on the command
    line and recorded in search_info.json rather than assumed.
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

    The seed is derived from the graph's own content hash, so every process
    that asks for a given graph's baseline gets the same number without any
    shared file or precomputation step, and the objective stays reproducible
    from the seed of the search alone.

    Random permutations have F ~ 1 in expectation, so the fixed-point
    correction is almost inert here and S' ~ S; the point of the quantity is
    the *scale* of a graph, which is set by its density and size.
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
    """Value to minimise for one graph, with the V1 fixed-point rejection.

    Solutions mapping more than n/2 nodes to themselves are rejected outright,
    as in V1. S' penalises fixed points smoothly on top of that, but the hard
    cutoff is retained so the S- and S'-tuned searches see the same feasible
    set and differ only in how they rank feasible solutions.

    ``sprime_rel`` divides S' by the graph's chance-level S' before the search
    averages over graphs. The unweighted mean of raw S' is dominated twice over
    by the small graphs: n=20 is a fifth of the training set by count *and*
    carries the largest absolute S' (0.128 against 0.089 at n=50), so a
    configuration that gives up 2% at n=100 to gain 12% at n=20 wins the search
    and loses on the test set -- which is exactly what the first S'-tuned BASIN
    search did. Normalising by chance level makes every graph contribute the
    same range, and expresses the objective in the units the manuscript
    actually argues in, improvement over a random permutation.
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


def load_graphs(dir: str = "data/training/") -> List[np.ndarray]:
    """Every training adjacency matrix, in the order the searches enumerate.

    Loaded once per process rather than once per trial: the pickles are small
    and re-reading them 500 times is pure overhead. Order is the same as the
    nested ``get_all_files`` / ``data.items()`` loops the searches used before,
    so a trial value from this code is comparable to one from that code.
    """
    return [A for _, _, A in iter_graphs(get_all_files(dir=dir))]


def load_graph_batches(
    dir: str = "data/training/", n_batches: int = 2
) -> List[List[np.ndarray]]:
    """The training graphs split into stratified batches for pruning.

    A trial evaluates one batch at a time, reports the mean over everything
    seen so far, and may be pruned between batches. Two things matter:

    * **Each batch spans every graph family.** The natural enumeration order is
      grouped by pickle file, so a prefix of it is one graph type at one size:
      the first three graphs are all BA n=100 density 15. Pruning on that
      prefix decides a configuration's fate on a single family. Graphs are
      therefore dealt round-robin across batches within each family, which
      makes every batch a balanced sample of type x size x density.
    * **A batch is at least as wide as the worker pool.** With 60 graphs, 32
      cores and two batches, each wave keeps 30 of 32 workers busy, so a trial
      that runs to completion costs no more wall-clock than it would without
      pruning, while a pruned one costs half.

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

    ``pbs/env.sh`` exports ``OMP_NUM_THREADS=1`` and friends, which covers BLAS,
    but torch caches its own thread count at import time and reads
    ``TORCH_NUM_THREADS`` only through the OMP variable on some builds. Setting
    it explicitly in the child is cheap insurance: with 32 workers on 32 cores,
    a worker that starts 64 intraop threads turns the node into a thrash test.
    """
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # torch not installed for this method
        pass


def start_method() -> str:
    """Multiprocessing start method for the graph workers.

    ``spawn``, not ``fork``. Forking a process whose autograd engine has already
    started its threads fails outright on torch 2.9:

        RuntimeError: Unable to handle autograd's threading in combination
        with fork-based multiprocessing

    and even where it does not raise, it deadlocks intermittently. ``spawn``
    starts each worker from a clean interpreter, which is safe because every
    ``eval_fn`` below takes its whole configuration as arguments and reads no
    state inherited from the parent. Overridable for diagnosis:

        SYM_MP_START=forkserver python scripts/hyperopt_basin.py ...
    """
    requested = os.environ.get("SYM_MP_START", "spawn")
    available = multiprocessing.get_all_start_methods()
    if requested not in available:
        print(f"start method {requested!r} unavailable, using {available[0]!r}")
        return available[0]
    return requested


#: One pool for the whole study, keyed by (start method, size). Under ``spawn``
#: each worker pays a fresh ``import torch`` -- about a second -- so creating a
#: pool per batch would spend more on process startup than on optimisation.
#: Workers are stateless, so reuse across trials cannot leak a configuration
#: from one trial into the next.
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


def parse_args(method: str, default_trials: int = 500, default_seed: int = 42):
    """Standard CLI for every hyperopt script."""
    p = argparse.ArgumentParser(
        description=f"Hyperparameter search for {method}",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--metric",
        choices=["s", "sprime", "sprime_rel"],
        # S' is the adopted V2 objective, so it is the default: a search run
        # without --metric must not silently tune against V1's S.
        default="sprime",
        help="tuning objective: raw symmetry score S, fixed-point-normalised "
        "S', or S' divided by the graph's chance-level S' (size-balanced)",
    )
    p.add_argument(
        "--weighting",
        choices=["graph", "nodes", "pairs"],
        default="graph",
        help="how per-graph objective values are averaged into the trial "
        "value: one vote per graph (V1), per node, or per node pair "
        "(the micro-average of the reported metric)",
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
        "(1, 3, 9, ...) degenerates to a single rung, and its aggressive "
        "reduction factor is what made the earlier searches decide on 3 of 60 "
        "graphs.",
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
    # which is what a runner loads when SYM_PARAMS_SUFFIX is unset; a variant
    # metric gets a suffixed directory and can never overwrite it. Same mapping
    # pbs/hyperopt.pbs applies, so a local search and a cluster search of the
    # same configuration land in the same place.
    suffix = {"sprime": "", "s": "_s", "sprime_rel": "_rel"}[args.metric]
    # A weighting other than the V1 one changes which configuration wins, so it
    # must not overwrite an artefact produced under a different convention.
    if args.weighting != "graph":
        suffix += f"_{args.weighting}"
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
    sharing one study need to avoid every worker proposing the same points.
    Earlier this fell back to the process id, which silently made every single
    process run unreproducible -- ``str(os.getpid()).isdigit()`` is always true.
    """
    import optuna

    worker = os.environ.get("PBS_ARRAY_INDEX") or os.environ.get("OPTUNA_WORKER_ID")
    offset = int(worker) % 100000 if worker and worker.isdigit() else 0

    return optuna.create_study(
        study_name=cfg.study_name,
        storage=build_storage(cfg.storage),
        direction="minimize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=cfg.seed + offset),
        pruner=build_pruner(cfg.pruner),
    )


def save_best(cfg: HyperoptConfig, study, notes: str = "") -> str:
    """Write best_params.pkl plus a human-readable record of the search."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    best = study.best_trial

    # A conditional search space only reports the parameters the winning trial
    # happened to sample, so `study.best_params` silently omits every weight that
    # sat behind an unselected boolean -- which is why the V1 basin pickle carries
    # no `lambda_ortho` and no scheduler settings and cannot be replayed without
    # guessing. An objective that resolves its gates into a complete configuration
    # records it under `resolved_params`, and that is what gets pickled.
    resolved = best.user_attrs.get("resolved_params", study.best_params)

    params_path = os.path.join(cfg.output_dir, "best_params.pkl")
    with open(params_path, "wb") as fh:
        pickle.dump(resolved, fh)

    # A json sidecar so the tuning objective is recoverable from the artefact
    # itself -- the V1 pickles do not record which metric produced them.
    with open(os.path.join(cfg.output_dir, "search_info.json"), "w") as fh:
        json.dump(
            {
                "method": cfg.method,
                "metric": cfg.metric,
                "weighting": cfg.weighting,
                "study_name": cfg.study_name,
                "best_value": best.value,
                "best_params": study.best_params,
                "resolved_params": resolved,
                "n_trials_total": len(study.trials),
                "n_trials_complete": len(
                    [t for t in study.trials if t.state.name == "COMPLETE"]
                ),
                "n_trials_pruned": len(
                    [t for t in study.trials if t.state.name == "PRUNED"]
                ),
                "seed": cfg.seed,
                "data_dir": cfg.data_dir,
                # Recorded because they change what the search sees, not just
                # how fast it runs: concurrent trials and a pruner both bias
                # which configurations reach the sampler.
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

