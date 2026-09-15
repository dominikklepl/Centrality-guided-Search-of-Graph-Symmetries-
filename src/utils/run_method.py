"""One driver for every population metaheuristic's ``run_*.py`` entry point.

The four entry points -- PSO, DE and their centrality-guided variants --
previously each carried their own ~250-line copy of the same loop: enumerate the
test graphs, skip what is already processed, run the optimiser under a pool, and
write the permutations. The copies drifted, and the drift was not cosmetic:
``run_pso.py`` defaulted to ``--max-iter 30000`` while ``run_pso_centrality.py``
defaulted to 200, a 150x budget asymmetry favouring the unguided arm of an
ablation whose purpose is to isolate the effect of guidance.
``run_pso_centrality.py`` also loaded the *simulated
annealing* parameter pickle and never used it, and ``run_aco_centrality.py``
imported ``optimize_multiple_runs`` from the unguided module, so the guided
runner ran the unguided algorithm.

Sharing the driver makes that class of bug unrepresentable: a guided run and its
unguided counterpart get the same defaults from the same parser, and the only
thing an entry point supplies is which optimiser to call and which parameter file
to read.

Hyperparameters come from ``hyperparameters/{method}_hyperopt{SUFFIX}/`` when
present and are overridden by anything given on the command line; a missing file
is reported and the built-in defaults are used, rather than silently loading
another method's parameters.
"""

import argparse
import multiprocessing
import os
import pickle
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.utils.cluster import available_cores  # noqa: E402
from src.utils.experiment_utils import (  # noqa: E402
    add_shard_args,
    collect_results_for_file,
    get_all_test_files,
    get_permutation_output_paths,
    hyperparams_path,
    is_already_processed,
    save_permutation_result,
    shard_cells,
)
from src.utils.objective import mixture_weights  # noqa: E402


def load_params(method: str) -> Dict:
    """Tuned parameters for ``method``, or an empty dict with a clear warning.

    Never falls back to another method's file. The guided PSO runner used to load
    ``sa_centrality``'s pickle, which was harmless only because the result was
    discarded; a silent fallback that *was* used would be far worse.
    """
    path = hyperparams_path(method)
    if not os.path.exists(path):
        print(f"No tuned parameters at {path}; using built-in defaults.")
        return {}
    with open(path, "rb") as f:
        params = pickle.load(f)
    print(f"Loaded tuned parameters for {method}: {params}")
    return dict(params)


def _one_restart(optimize, A, run_seed, call_params):
    """One restart, as a module-level function so a pool can pickle it."""
    t0 = time.time()
    P, value, fp = optimize(A, seed=int(run_seed), **call_params)
    return np.asarray(P).argmax(axis=1), float(value), int(fp), time.time() - t0


def process_graph(
    graph_file: str,
    graph_idx: int,
    algorithm: str,
    optimize: Callable,
    params: Dict,
    num_restarts: int,
    seed: int,
    restart_workers: int = 1,
) -> Optional[Dict]:
    """Run one optimiser over one graph ``num_restarts`` times and save the lot."""
    print(f"Processing {graph_file}, graph index {graph_idx}")
    try:
        with open(graph_file, "rb") as f:
            A = np.asarray(pickle.load(f)[graph_idx], dtype=float)
        graph_type = os.path.basename(os.path.dirname(graph_file))

        total_start = time.time()
        rng = np.random.default_rng(seed)
        seeds = rng.integers(0, 2**32 - 1, size=num_restarts)

        # The inner restart count travels in the tuned pickle, so a method is
        # evaluated with the same best-of-k it was selected under. 1 only for a
        # pickle written before the key existed.
        call_params = dict(params)
        call_params.setdefault("n_runs", 1)
        # `guidance_blend` is the tuner's name for the mode; the optimisers read
        # the same value under `centrality_type` and would reject the duplicate
        # as an unexpected keyword. The weights come back through
        # `mixture_weights`, which raises rather than silently guessing uniform
        # when the pickle says "mixture" and carries none.
        if "guidance_blend" in call_params:
            del call_params["guidance_blend"]
            call_params["weights"] = mixture_weights(params)

        perms, values, fixed_points, run_times = [], [], [], []
        # Restart `i` is a pure function of `seeds[i]`, so spreading the
        # restarts over a pool is bit-identical to the sequential loop. It
        # matters only when the outer pool has nothing to do: a benchmark
        # network is one graph, so without this the 20 restarts run serially
        # on one core of the 32 the job holds.
        restart_args = [(optimize, A, s, call_params) for s in seeds]
        if restart_workers > 1 and num_restarts > 1:
            with multiprocessing.Pool(
                processes=min(restart_workers, num_restarts)
            ) as rpool:
                outcomes = rpool.starmap(_one_restart, restart_args)
        else:
            outcomes = [_one_restart(*a) for a in restart_args]
        for i, (perm, value, fp, dt) in enumerate(outcomes):
            perms.append(perm)
            values.append(value)
            fixed_points.append(fp)
            run_times.append(dt)
            print(
                f"  run {i + 1}/{num_restarts}: value={value:.6f} "
                f"F={fp} time={dt:.2f}s"
            )

        best_idx = int(np.argmin(values))
        median_idx = int(np.argsort(values)[len(values) // 2])
        max_idx = int(np.argmax(values))
        total_time = time.time() - total_start

        print(
            f"  graph {graph_idx}: min={values[best_idx]:.6f} "
            f"median={np.median(values):.6f} max={values[max_idx]:.6f} "
            f"({total_time:.2f}s)"
        )

        _, _, _, pickle_base_name = get_permutation_output_paths(
            graph_file, graph_idx, graph_type, algorithm
        )
        save_permutation_result(
            perms[best_idx],
            graph_file,
            graph_idx,
            graph_type,
            algorithm,
            all_permutations=perms,
            all_values=values,
            all_fixed_points=fixed_points,
        )

        return {
            "file": graph_file,
            "index": graph_idx,
            "permutation": perms[best_idx],
            "time": float(np.mean(run_times)),
            "total_time": total_time,
            "value": values[best_idx],
            "graph_type": graph_type,
            "base_name": pickle_base_name,
            "n_iter": params.get("max_iter"),
            "fixed_points": fixed_points[best_idx],
            "all_permutations": [
                {"permutation": p, "value": v, "fixed_points": f, "run": i}
                for i, (p, v, f) in enumerate(zip(perms, values, fixed_points))
            ],
            "median_value": float(np.median(values)),
            "max_value": values[max_idx],
            "min_value_fixed_points": fixed_points[best_idx],
            "median_value_fixed_points": fixed_points[median_idx],
            "max_value_fixed_points": fixed_points[max_idx],
            "restarts": num_restarts,
        }

    except Exception as e:  # noqa: BLE001 -- one bad graph must not kill the pool
        print(f"Error processing {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None


def build_parser(algorithm: str, guided: bool) -> argparse.ArgumentParser:
    """The same options for every method, so no arm can be under-budgeted.

    Every optimiser default lives in its own class; the parser leaves these at
    ``None`` and only forwards what the user actually set, so a tuned pickle is
    not overwritten by a parser default that nobody chose.
    """
    p = argparse.ArgumentParser(description=f"Run {algorithm} on the test graphs")
    p.add_argument("--max-iter", type=int, help="iteration budget")
    p.add_argument("--patience", type=int, help="iterations without improvement before stopping")
    p.add_argument("--restarts", type=int, default=5, help="independent runs per graph")
    p.add_argument("--metric", choices=["s", "sprime"], help="objective to optimise")
    if guided:
        p.add_argument("--centrality-weight", type=float, help="strength of the centrality guidance")
        p.add_argument(
            "--centrality-type",
            choices=["eigenvector", "betweenness", "degree", "clustering"],
            help="which centrality defines the similarity matrix",
        )
    p.add_argument("--graph-type", type=str, help="only this graph type (BA, ER, LRM_ER_rewired)")
    p.add_argument("--file", type=str, help="only this file (full path)")
    p.add_argument("--index", type=int, help="only this graph index")
    p.add_argument("--no-parallel", action="store_true", help="run in a single process")
    p.add_argument(
        "--restart-workers",
        type=int,
        default=1,
        help="spread one graph's restarts over this many processes",
    )
    p.add_argument("--all", action="store_true", help="process every test file")
    add_shard_args(p)
    return p


def main(algorithm: str, optimize: Callable, param_method: Optional[str] = None,
         guided: bool = False) -> None:
    """Entry point body shared by every ``run_*.py``.

    ``algorithm`` names the solutions subdirectory; ``param_method`` names the
    hyperparameter directory (defaults to ``algorithm``).
    """
    args = build_parser(algorithm, guided).parse_args()

    params = load_params(param_method or algorithm)
    # CLI overrides, but only for options the user actually passed.
    for key in ("max_iter", "patience", "metric", "centrality_weight", "centrality_type"):
        value = getattr(args, key, None)
        if value is not None:
            params[key] = value

    if args.all:
        args.graph_type = None

    if args.file:
        if not os.path.exists(args.file):
            print(f"Error: file {args.file} does not exist")
            return
        all_files = {os.path.basename(os.path.dirname(args.file)): [args.file]}
    else:
        all_files = get_all_test_files(args.graph_type)

    n_files = sum(len(f) for f in all_files.values())
    print(f"Found {n_files} test files across {len(all_files)} graph types")

    tasks = []
    for graph_type, file in shard_cells(all_files, args.num_tasks, args.task_index):
        try:
            with open(file, "rb") as f:
                num_graphs = len(pickle.load(f))
        except Exception as e:  # noqa: BLE001
            print(f"  Error loading {file}: {e}")
            continue
        for idx in range(num_graphs):
            if args.index is not None and idx != args.index:
                continue
            if is_already_processed(file, idx, graph_type, algorithm=algorithm):
                continue
            tasks.append((file, idx))

    print(f"Scheduled {len(tasks)} graph tasks")
    if not tasks:
        print("Nothing to do.")
        return

    # A pool worker is a daemon and cannot start children, so restart pooling
    # is only available when the outer pool is not used. That is exactly the
    # case it exists for: a single graph.
    use_outer_pool = not args.no_parallel and len(tasks) > 1
    restart_workers = 1 if use_outer_pool else args.restart_workers
    if use_outer_pool and args.restart_workers > 1:
        print("--restart-workers ignored: more than one graph, pooling over graphs")

    call_args = [
        (file, idx, algorithm, optimize, params, args.restarts, 42 + idx,
         restart_workers)
        for file, idx in tasks
    ]

    results = []
    if use_outer_pool:
        workers = available_cores(reserve=1)
        print(f"Using {workers} worker processes")
        with multiprocessing.Pool(processes=workers) as pool:
            results = [r for r in pool.starmap(process_graph, call_args) if r]
    else:
        print("Running in a single process")
        results = [r for r in (process_graph(*a) for a in call_args) if r]

    by_file: Dict[str, list] = {}
    for r in results:
        by_file.setdefault(r["file"], []).append(r)
    print("\nCollecting results by file...")
    for file_results in by_file.values():
        collect_results_for_file(file_results, algorithm=algorithm)

    print(f"Processed {len(results)} graphs. Done.")
