#!/usr/bin/env python3
"""Run tabu search (plain arm, TS) on the test graphs.

Mirrors `run_annealing.py`: same CLI, same skip-if-processed behaviour, same
output layout, and the same `Value` convention -- the raw S = ||A - PAP^T||_F^2
/ (n(n-1)) is what goes in the CSV, and `scripts/collect_results.py` forms S'
from it and the recorded fixed-point count.
"""

import argparse
import csv
import multiprocessing
import os
import pickle
import sys
import time
import traceback

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

from src.utils.experiment_utils import (  # noqa: E402
    add_shard_args,
    restart_seed,
    shard_cells,
    hyperparams_path,
    get_all_test_files,
    is_already_processed,
    collect_results_for_file,
    save_permutation_result,
    get_permutation_output_paths,
)
from src.tabu.tabu import robust_tabu  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402
from src.utils.objective import max_fixed_points  # noqa: E402

ALGORITHM = "tabu"


def load_best_params():
    """The plain arm's tuned parameters, read on demand rather than on import.

    `run_tabu_centrality` imports this module for its scheduling and saving, so
    a module-level read would make the guided arm depend on the plain arm's
    parameter directory existing under whatever SYM_PARAMS_SUFFIX is set --
    which is how the SGTS-mix run died at import time.
    """
    with open(hyperparams_path(ALGORITHM), "rb") as f:
        params = pickle.load(f)
    print(f"Loaded optimized hyperparameters: {params}")
    return params


def raw_score(A, permutation):
    """S = ||A - P A P^T||_F^2 / (n(n-1)), the value the CSVs store."""
    N = A.shape[0]
    P = np.zeros((N, N))
    P[np.arange(N), permutation] = 1
    return np.linalg.norm(A - P @ A @ P.T, ord="fro") ** 2 / (N * (N - 1))


def search(A, params, seed):
    return robust_tabu(
        A,
        iterations=int(params["iterations"]),
        tenure_lo=params["tenure_lo_ratio"],
        tenure_hi=params["tenure_lo_ratio"] + params["tenure_span"],
        # 4 unless the pickle says otherwise, not tuned: matches SA's hard-coded
        # runs=4 so the per-run budget is comparable. Distinct from --restarts,
        # the 5 recorded runs. The adopted pickle carries no `runs` key, so the
        # reported TS arm is 4 x 30000 exactly as before; the key exists so the
        # schedule control (plain TS at SGTS-A's 12 x 10000 split) can be run
        # through this same code path rather than a near-copy of it.
        runs=int(params.get("runs", 4)),
        seed=seed,
        # Absent, the cap is the admissibility rule itself, 0.25n -- the same
        # one the search was tuned under, so evaluation cannot return a solution
        # tuning would have called collapsed. --max-fixed-points tightens it
        # further, so the constrained comparison (does TS still beat BASIN when
        # fixed points are banned outright?) uses the same search rather than a
        # post-hoc filter over restarts.
        # (`is None`, not a truth test: 0 is a legal cap and means "banned".)
        fp=(max_fixed_points(A.shape[0])
            if params.get("max_fixed_points") is None
            else params["max_fixed_points"]),
        # Recorded by the tuner, so evaluation stops on exactly the rule the
        # search was scored under.
        patience=params.get("patience"),
    )


def save_arm_log(all_extras, graph_file, graph_idx, graph_type, algorithm):
    """Write the per-run bandit diagnostics beside the permutations, or nothing.

    One row per recorded run: the arm the selector settled on, how the pulls were
    distributed, and the best S' each arm returned. Kept in its own file rather
    than as extra columns on the permutation CSV because the column set is
    arm-set-dependent and `scripts/collect_results.py` parses that CSV by
    position.

    Returns the path written, or None when the search returned no diagnostics --
    which is the normal case for every arm except SGTS-A.
    """
    rows = [(i, e) for i, e in enumerate(all_extras) if e]
    if not rows:
        return None

    # Union across runs, not the first run's keys: an arm that is never pulled in
    # one run still has to keep its column, or the rows stop lining up.
    arm_names = sorted({a for _, e in rows for a in e.get("arm_pulls", {})})
    output_dir, _, _, pickle_base = get_permutation_output_paths(
        graph_file, graph_idx, graph_type, algorithm)
    path = os.path.join(output_dir, f"{pickle_base}_arms_sim{graph_idx}.csv")

    header = (["Run", "Selected_Arm", "Restarts", "Iterations_Used"]
              + [f"Pulls_{a}" for a in arm_names]
              + [f"Best_SPrime_{a}" for a in arm_names])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, e in rows:
            pulls, best = e.get("arm_pulls", {}), e.get("arm_best", {})
            w.writerow([i, e.get("selected_arm", ""), e.get("restarts", ""),
                        e.get("iterations_used", "")]
                       + [pulls.get(a, 0) for a in arm_names]
                       + [best.get(a, "") for a in arm_names])
    return path


def process_graph(graph_file, graph_idx, num_restarts=5, seed=42, params=None,
                  algorithm=ALGORITHM, search_fn=None):
    """One graph, `num_restarts` recorded runs.

    `algorithm` and `search_fn` are arguments rather than module globals so the
    guided arm can reuse this body unchanged; both are module-level names, so
    they pickle for `multiprocessing`.
    """
    params = load_best_params() if params is None else params
    search_fn = search if search_fn is None else search_fn
    print(f"Processing {graph_file}, graph index {graph_idx} with {num_restarts} restarts")

    try:
        with open(graph_file, "rb") as f:
            A = pickle.load(f)[graph_idx]

        graph_type = os.path.basename(os.path.dirname(graph_file))
        total_start_time = time.time()

        all_permutations, all_values, all_fixed_points, all_run_times = [], [], [], []
        # Per-run diagnostics a search may optionally hand back as a third
        # return value. Only SGTS-A uses it, to record which guidance arm the
        # bandit selected -- the direct evidence for the instance-dependence
        # claim, which the S' numbers cannot supply. Left empty by the plain and
        # guided arms, whose two-tuple return is unchanged.
        all_extras = []
        for i in range(num_restarts):
            run_start_time = time.time()
            outcome = search_fn(
                A, params, restart_seed(graph_file, graph_idx, i, seed))
            permutation = outcome[0]
            all_extras.append(outcome[2] if len(outcome) > 2 else None)
            run_time = time.time() - run_start_time

            value = raw_score(A, permutation)
            num_fixed_points = sum(i == p for i, p in enumerate(permutation))

            all_permutations.append(permutation)
            all_values.append(value)
            all_fixed_points.append(num_fixed_points)
            all_run_times.append(run_time)
            print(f"  Run {i+1}/{num_restarts}: value={value:.4f}, "
                  f"fixed points={num_fixed_points}, time={run_time:.2f}s")

        total_time = time.time() - total_start_time

        min_idx = int(np.argmin(all_values))
        max_idx = int(np.argmax(all_values))
        median_value = float(np.median(all_values))
        median_value_idx = int(np.argsort(all_values)[len(all_values) // 2])

        print(f"  Summary for graph {graph_idx}: min {all_values[min_idx]:.4f}, "
              f"median {median_value:.4f}, max {all_values[max_idx]:.4f}, "
              f"total {total_time:.2f}s")

        csv_file = save_permutation_result(
            all_permutations[min_idx],
            graph_file,
            graph_idx,
            graph_type,
            algorithm,
            all_permutations=all_permutations,
            all_values=all_values,
            all_fixed_points=all_fixed_points,
        )
        print(f"  Saved all {num_restarts} permutations to {csv_file}")

        arm_file = save_arm_log(all_extras, graph_file, graph_idx, graph_type,
                                algorithm)
        if arm_file is not None:
            print(f"  Saved per-run arm selections to {arm_file}")

        return {
            "file": graph_file,
            "index": graph_idx,
            "permutation": all_permutations[min_idx],
            "time": float(np.mean(all_run_times)),
            "total_time": total_time,
            "value": all_values[min_idx],
            "graph_type": graph_type,
            # The algorithm-prefixed stem, not the graph file's own stem:
            # collect_results_for_file turns it into {algorithm}_time_{stem}.csv,
            # which is the name scripts/collect_results.py looks for when it
            # recomputes the S' order statistics.
            "base_name": get_permutation_output_paths(
                graph_file, graph_idx, graph_type, algorithm, create_dirs=False)[3],
            # `iterations` for the two tabu arms, `refine_iterations` for the
            # memetic arm in run_basin_ts.py, which reuses this body.
            "n_iter": int(params.get("iterations", params.get("refine_iterations", 0))),
            "fixed_points": all_fixed_points[min_idx],
            "all_permutations": [
                {"permutation": all_permutations[i], "value": all_values[i],
                 "fixed_points": all_fixed_points[i], "run": i}
                for i in range(num_restarts)
            ],
            "median_value": median_value,
            "max_value": all_values[max_idx],
            "min_value_fixed_points": all_fixed_points[min_idx],
            "median_value_fixed_points": all_fixed_points[median_value_idx],
            "max_value_fixed_points": all_fixed_points[max_idx],
            "restarts": num_restarts,
        }

    except Exception as e:
        print(f"Error processing {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None


def build_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--restarts", type=int, default=5,
                        help="Independent recorded runs per graph (default: 5)")
    parser.add_argument("--iterations", type=int,
                        help="Override the tuned iteration budget")
    parser.add_argument("--patience", type=int,
                        help="Stop a run after this many iterations without an "
                             "improvement (default: the tuned value, if any)")
    parser.add_argument("--max-fixed-points", type=int,
                        help="Cap tr(P) during the search (default: n-2, which "
                             "bars only the identity). 0 bans fixed points.")
    parser.add_argument("--graph-type", type=str,
                        help="Only process one graph type (BA, ER, LRM_ER_rewired)")
    parser.add_argument("--file", type=str, help="Only process this file (full path)")
    parser.add_argument("--index", type=int, help="Only process this graph index")
    # Graph-level sharding, for a corpus that is ONE cell per job. --num-tasks
    # shards by cell, which is right for the synthetic set (44 cells) and useless
    # for a cohort: ESO is four pickles, so --num-tasks 12 hands every subject to
    # shard 0 and idles eleven jobs. These two split the graphs *inside* the cell
    # instead, by `graph_idx % shards`, so the split is a residue class and
    # survives a resume the same way cell sharding does.
    #
    # The cost is the cell's timing CSV: collect_results_for_file opens
    # `{algo}_time_{stem}.csv` with mode 'w' and writes only the graphs this
    # invocation ran, so N shards of one cell each overwrite the others and the
    # file ends up holding 1/N of the cell. That is why this is NOT the way to
    # shard the synthetic set -- collect_results.py takes a cell's rows from that
    # file. It is safe on the connectomes, which are scored by
    # scripts/hemispheric_alignment.py off Permutations/ and never read the
    # timing CSV. Use --num-tasks everywhere else.
    parser.add_argument("--graph-shards", type=int, default=1,
                        help="Split the graphs WITHIN each cell into this many "
                             "shards (connectomes only -- see --graph-shard)")
    parser.add_argument("--graph-shard", type=int, default=0,
                        help="Which graph-level shard this process runs, 0-based")
    parser.add_argument("--no-parallel", action="store_true",
                        help="Disable parallel processing")
    parser.add_argument("--all", action="store_true",
                        help="Process all files in the test directory")
    add_shard_args(parser)
    return parser


def run(algorithm, search_fn, args, params):
    if args.all:
        args.graph_type = None

    if args.file:
        if not os.path.exists(args.file):
            print(f"Error: File {args.file} does not exist")
            return
        all_files = {os.path.basename(os.path.dirname(args.file)): [args.file]}
    else:
        all_files = get_all_test_files(args.graph_type)

    print(f"Found {sum(len(f) for f in all_files.values())} test files "
          f"across {len(all_files)} graph types")

    use_parallel = not args.no_parallel
    num_cpus = available_cores(reserve=1) if use_parallel else 1
    print(f"Using {num_cpus} CPU cores" if use_parallel
          else "Running in single-process mode (no parallelism)")

    all_tasks = []
    for graph_type, file in shard_cells(all_files, args.num_tasks, args.task_index):
        try:
            with open(file, "rb") as f:
                num_graphs = len(pickle.load(f))
        except Exception as e:
            print(f"  Error loading {file}: {e}")
            traceback.print_exc()
            continue
        if not 0 <= args.graph_shard < args.graph_shards:
            raise SystemExit(f"--graph-shard must be in [0, {args.graph_shards})")
        for graph_idx in range(num_graphs):
            if args.index is not None and graph_idx != args.index:
                continue
            if (args.graph_shards > 1
                    and graph_idx % args.graph_shards != args.graph_shard):
                continue
            if is_already_processed(file, graph_idx, graph_type, algorithm=algorithm):
                print(f"  Skipping already processed graph {graph_idx} in {file}")
                continue
            all_tasks.append((file, graph_idx))

    print(f"Scheduled {len(all_tasks)} total graph processing tasks")
    if not all_tasks:
        print("No tasks to run. Exiting.")
        return

    results, file_results = [], {}
    call_args = [(file, idx, args.restarts, 42 + idx, params, algorithm, search_fn)
                 for file, idx in all_tasks]

    if use_parallel and len(all_tasks) > 1:
        with multiprocessing.Pool(processes=num_cpus) as pool:
            produced = pool.starmap(process_graph, call_args)
    else:
        produced = [process_graph(*a) for a in call_args]

    for result in produced:
        if result:
            results.append(result)
            file_results.setdefault(result["file"], []).append(result)

    print("\nCollecting results by file...")
    for file_result_list in file_results.values():
        if file_result_list:
            collect_results_for_file(file_result_list, algorithm=algorithm)

    print(f"Processed {len(results)} graphs in total.")
    print("Done!")


def main():
    parser = build_parser("Run tabu search (TS) on the test graphs")
    args = parser.parse_args()

    params = dict(load_best_params())
    if args.iterations is not None:
        params["iterations"] = args.iterations
    if args.patience is not None:
        params["patience"] = args.patience
    if args.max_fixed_points is not None:
        params["max_fixed_points"] = args.max_fixed_points
    print(f"Using hyperparameters: {params}")

    run(ALGORITHM, search, args, params)


if __name__ == "__main__":
    main()
