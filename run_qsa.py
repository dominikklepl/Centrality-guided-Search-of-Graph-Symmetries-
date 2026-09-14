#!/usr/bin/env python3

import os
import sys
import pickle
import numpy as np
import time
import argparse
import multiprocessing
import traceback
from tqdm import tqdm

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

# Import utility functions
from src.utils.experiment_utils import (  # noqa: E402
    add_shard_args,
    shard_cells,
    hyperparams_path,
    get_all_test_files,
    is_already_processed,
    collect_results_for_file,
    save_permutation_result,
    get_permutation_output_paths,
)

# Import QSA algorithm
from src.qsa.opt import QSA  # noqa: E402
from src.qsa.hybrid import DEFAULT_ARMS as QSA_DEFAULT_ARMS  # noqa: E402
from src.qsa.hybrid import hybrid_qsa  # noqa: E402
from src.qsa.qsa_centrality import CentralityQSA, restart_matrices  # noqa: E402
from src.utils.cluster import available_cores
from src.utils.objective import (  # noqa: E402
    hungarian_decode_feasible,
    mixture_weights,
    objective,
)

# Which arm this process evaluates. `run_qsa_centrality.py` and
# `run_qsa_hybrid.py` set the variable and re-enter here, so all three arms share
# one loop, one rounding and one best-of-k rule -- the same switch name the tuner
# uses (see scripts/hyperopt_qsa.py).
VARIANT = os.environ.get("SYM_QSA_VARIANT", "qsa").lower()
if VARIANT not in ("qsa", "sgqsa", "hybrid"):
    raise SystemExit(
        f"SYM_QSA_VARIANT must be 'qsa', 'sgqsa' or 'hybrid', got {VARIANT!r}"
    )
ALGORITHM = {"qsa": "qsa", "sgqsa": "qsa_centrality", "hybrid": "qsa_hybrid"}[VARIANT]

# Load optimized hyperparameters
HYPERPARAMS_PATH = hyperparams_path(ALGORITHM)
with open(HYPERPARAMS_PATH, "rb") as f:
    BEST_PARAMS = pickle.load(f)

print(f"Loaded optimized hyperparameters for {ALGORITHM}: {BEST_PARAMS}")


def _qsa_restart(
    A, n, c, steps, init_method, matrices, inner_runs, seed, run_idx, num_restarts
):
    """One recorded restart, as a top-level callable so a Pool can own it.

    Split out of ``process_graph`` unchanged. The restart body was always a pure
    function of ``run_idx`` -- its seed is ``seed + run_idx * inner_runs + inner``
    -- so pooling over restarts returns bit-identical results to the sequential
    loop, which is the property that lets a benchmark network be parallelised at
    all. The runners' own pool is over *graphs*, and a benchmark network is one
    graph, so without this a 20-restart run at n=379 is 159 h of wall time that
    no queue walltime can hold.
    """
    method_start_time = time.time()

    perm_vector, symmetry_score = None, float("inf")
    best_sprime = float("inf")

    if VARIANT == "hybrid":
        # The bandit spends the same `inner_runs` restarts the other two
        # arms get, and says so: `budget` is asserted inside, so this arm
        # can never win by being handed more Frank-Wolfe iterations.
        stats = {}
        P, best_sprime = hybrid_qsa(
            A,
            c=c,
            max_iter=steps,
            tol=BEST_PARAMS.get("tol", 1e-8),
            runs=inner_runs,
            init_method=init_method,
            centrality_type=BEST_PARAMS.get("centrality_type", "eigenvector"),
            division_constant=BEST_PARAMS.get(
                "centrality_division_constant", 1.0),
            weights=mixture_weights(BEST_PARAMS),
            arms=BEST_PARAMS.get("arms", QSA_DEFAULT_ARMS),
            policy=BEST_PARAMS.get("policy", "racing"),
            r0_frac=BEST_PARAMS.get("r0_frac", 0.5),
            ucb_c=BEST_PARAMS.get("ucb_c", 1.0),
            budget=inner_runs * steps,
            seed=seed + run_idx * inner_runs,
            stats=stats,
        )
        PAP = P @ A @ P.T
        symmetry_score = (
            np.linalg.norm(A - PAP, ord="fro") ** 2 / (n * (n - 1)))
        perm_vector = np.argmax(P, axis=1)
        # The selected arm is the evidence for the instance-dependence
        # claim, so it is printed per run and not only aggregated.
        print(f"    Run {run_idx + 1}: arm={stats.get('selected_arm')} "
              f"pulls={stats.get('arm_pulls')}")
        inner_range = ()
    else:
        inner_range = range(inner_runs)

    for inner in inner_range:
        # Different seed for each recorded run and each inner restart
        run_seed = seed + run_idx * inner_runs + inner

        # Initialize the QSA solver
        common = dict(
            max_iter=steps,  # Maximum number of Frank-Wolfe iterations
            tol=BEST_PARAMS.get("tol", 1e-8),  # Convergence tolerance
            rng=run_seed,  # Random seed for reproducibility
            verbose=False,  # Don't show progress bar
        )
        M = None if matrices is None else matrices[inner]
        if matrices is None:
            qsa = QSA(**common)
        else:
            qsa = CentralityQSA(
                centrality_weight=BEST_PARAMS["centrality_weight"],
                centrality_type=BEST_PARAMS["centrality_type"],
                centrality_division_constant=BEST_PARAMS[
                    "centrality_division_constant"
                ],
                **common,
            )

        # Solve the approximate symmetry problem
        result = qsa.solve(A=A, c=c, P0=init_method, M=M)

        # Extract the doubly stochastic matrix P
        P_ds = result["P"]

        # Round to a permutation, falling back to a diagonal-forbidden
        # assignment if the relaxation has collapsed onto the identity --
        # which under B = A is the global optimum of the unbounded
        # objective, not a rare accident. Same helper the search uses, so
        # tuning and evaluation round the same way.
        P = hungarian_decode_feasible(P_ds)

        # Calculate symmetry score. The stored value stays S, as every
        # other runner stores it, but the best-of-k choice is made on
        # S' -- the quantity the search selected configurations on, and
        # the one reported.
        PAP = P @ A @ P.T
        score = np.linalg.norm(A - PAP, ord="fro") ** 2 / (n * (n - 1))
        if objective(A, P, "sprime") < best_sprime:
            best_sprime = objective(A, P, "sprime")
            perm_vector, symmetry_score = np.argmax(P, axis=1), score

    method_time = time.time() - method_start_time

    # Count fixed points
    num_fixed_points = sum(i == p for i, p in enumerate(perm_vector))


    print(
        f"    Run {run_idx + 1}/{num_restarts}: score={symmetry_score:.6f}, fixed_points={num_fixed_points}, time={method_time:.2f}s"
    )

    return perm_vector, symmetry_score, num_fixed_points, method_time


def process_graph(
    graph_file, graph_idx, steps, num_restarts=5, seed=42, restart_workers=1
):
    """Process a single graph using QSA with the optimized initialization method.

    Run the algorithm multiple times to get more robust results.
    """
    print(
        f"Processing {graph_file}, graph index {graph_idx} with {num_restarts} restarts"
    )

    try:
        # Load graph
        with open(graph_file, "rb") as f:
            graphs = pickle.load(f)
            A = graphs[graph_idx]

        # Extract info from filename
        graph_type = os.path.basename(os.path.dirname(graph_file))

        # Run QSA algorithm with different initialization methods
        total_start_time = time.time()
        n = A.shape[0]

        # Use the penalty parameter c from optimized hyperparameters
        c = BEST_PARAMS.get("c", 10.0)  # Penalty value for diagonal elements

        # Use the optimized initialization method. The tuner records it under
        # `init_method`; reading only `P0` silently pinned every evaluation to
        # barycenter regardless of what the search selected.
        init_method = BEST_PARAMS.get("init_method", BEST_PARAMS.get("P0", "barycenter"))

        # One guidance matrix per inner restart, from the tuned blend: under
        # "all" a different centrality measure each time, under "mixture" the
        # same blended matrix every time. `None` in the unguided arm, which then
        # runs the identical solver.
        matrices = None
        if VARIANT == "sgqsa":
            matrices = restart_matrices(
                A, dict(BEST_PARAMS, weights=mixture_weights(BEST_PARAMS)),
                BEST_PARAMS.get("n_runs", 1),
            )

        # Store results from multiple runs
        all_permutations = []
        all_values = []
        all_fixed_points = []
        all_run_times = []

        print(f"  Initialization method: {init_method}")

        # Inner restarts, best-of-k on the score, read from the tuned pickle so
        # QSA is evaluated with the budget it was selected under. Barycenter
        # initialisation is deterministic, so its restarts return the identical
        # answer and collapse to one -- unless the guidance differs between them,
        # which under the "all" blend it does, making four barycenter solves four
        # genuinely different solves. Same rule as scripts/hyperopt_qsa.py.
        varies = matrices is not None and BEST_PARAMS.get("centrality_type") == "all"
        inner_runs = (
            1
            if init_method == "barycenter" and not varies
            else BEST_PARAMS.get("n_runs", 1)
        )

        restart_args = [
            (A, n, c, steps, init_method, matrices, inner_runs, seed, r, num_restarts)
            for r in range(num_restarts)
        ]
        # starmap preserves order, so `Run` in the CSV still numbers the restarts
        # in the order their seeds were derived, pooled or not.
        if restart_workers > 1 and num_restarts > 1:
            with multiprocessing.Pool(
                processes=min(restart_workers, num_restarts)
            ) as pool:
                restart_results = pool.starmap(_qsa_restart, restart_args)
        else:
            restart_results = [_qsa_restart(*a) for a in restart_args]

        for perm_vector, symmetry_score, num_fixed_points, method_time in restart_results:
            all_permutations.append(perm_vector)
            all_values.append(symmetry_score)
            all_fixed_points.append(num_fixed_points)
            all_run_times.append(method_time)

        # Find the best, median, and worst results
        min_idx = np.argmin(all_values)
        max_idx = np.argmax(all_values)
        median_idx = np.argsort(all_values)[len(all_values) // 2]

        best_permutation = all_permutations[min_idx]
        best_value = all_values[min_idx]
        best_fixed_points = all_fixed_points[min_idx]

        median_value = all_values[median_idx]
        median_fixed_points = all_fixed_points[median_idx]

        max_value = all_values[max_idx]
        max_fixed_points = all_fixed_points[max_idx]

        avg_time = np.mean(all_run_times)

        solution_time = time.time() - total_start_time

        print(f"  Summary for graph {graph_idx}:")
        print(f"    Min score: {best_value:.4f} with {best_fixed_points} fixed points")
        print(
            f"    Median score: {median_value:.4f} with {median_fixed_points} fixed points"
        )
        print(f"    Max score: {max_value:.4f} with {max_fixed_points} fixed points")
        print(
            f"    Avg time per run: {avg_time:.2f}s, total time: {solution_time:.2f}s"
        )

        # Get output paths and save permutation
        _, _, _, pickle_base_name = get_permutation_output_paths(
            graph_file, graph_idx, graph_type, ALGORITHM
        )

        # Save all permutations to the same CSV file
        csv_file = save_permutation_result(
            best_permutation,
            graph_file,
            graph_idx,
            graph_type,
            ALGORITHM,
            all_permutations=all_permutations,
            all_values=all_values,
            all_fixed_points=all_fixed_points,
        )

        print(f"  Saved all {len(all_permutations)} permutations to {csv_file}")

        # Create a list of all permutations to return
        all_perms_list = []
        for i in range(num_restarts):
            perm_dict = {
                "permutation": all_permutations[i],
                "value": all_values[i],
                "fixed_points": all_fixed_points[i],
                "run": i,
                "init_method": init_method,
            }
            all_perms_list.append(perm_dict)

        return {
            "file": graph_file,
            "index": graph_idx,
            "permutation": best_permutation,
            "time": avg_time,  # Average time per run
            "total_time": solution_time,
            "value": best_value,
            "graph_type": graph_type,
            "base_name": pickle_base_name,
            "n_iter": steps,
            "fixed_points": best_fixed_points,
            "init_method": init_method,
            "min_value": best_value,
            "median_value": median_value,
            "max_value": max_value,
            "min_value_fixed_points": best_fixed_points,
            "median_value_fixed_points": median_fixed_points,
            "max_value_fixed_points": max_fixed_points,
            "all_permutations": all_perms_list,  # Store all permutations and their metrics
            "num_restarts": num_restarts,
            "restarts": num_restarts,
        }

    except Exception as e:
        print(f"Error processing {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None


def main():
    """Process all test graphs with QSA algorithm."""

    parser = argparse.ArgumentParser(description="Run QSA algorithm on test graphs")
    parser.add_argument(
        "--steps",
        type=int,
        default=BEST_PARAMS.get("max_iter", 100000),
        help=(
            "Maximum Frank-Wolfe iterations (default: "
            f"{BEST_PARAMS.get('max_iter', 100000)}, from the tuned pickle so "
            "tuning and evaluation cannot disagree)"
        ),
    )
    parser.add_argument(
        "--restarts",
        type=int,
        default=5,
        help="Number of times to run each initialization method (default: 5)",
    )
    parser.add_argument(
        "--c",
        type=float,
        help=f"Penalty parameter for fixed points (default: {BEST_PARAMS.get('c', 10.0)})",
    )
    parser.add_argument(
        "--tol",
        type=float,
        help=f"Convergence tolerance (default: {BEST_PARAMS.get('tol', 1e-8)})",
    )
    parser.add_argument(
        "--graph-type",
        type=str,
        help="Only process specific graph type (BA, ER, LRM_ER_rewired)",
    )
    parser.add_argument(
        "--file", type=str, help="Only process specific file (full path)"
    )
    parser.add_argument("--index", type=int, help="Only process specific graph index")
    parser.add_argument(
        "--no-parallel", action="store_true", help="Disable parallel processing"
    )
    parser.add_argument(
        "--restart-workers",
        type=int,
        default=1,
        help=(
            "Processes to spread one graph's recorded restarts over. Default 1, "
            "i.e. the sequential loop every collected result was produced by. "
            "Raise it only for a single-graph run -- a benchmark network -- where "
            "the graph-level pool has nothing to spread; set OMP_NUM_THREADS=1 "
            "alongside it or the workers oversubscribe through BLAS."
        ),
    )
    parser.add_argument(
        "--all", action="store_true", help="Process all files in data/test directory"
    )
    add_shard_args(parser)
    args = parser.parse_args()

    # Override hyperparameters if specified
    if args.c is not None:
        BEST_PARAMS["c"] = args.c
    if args.tol is not None:
        BEST_PARAMS["tol"] = args.tol

    print(f"Using hyperparameters: {BEST_PARAMS}")
    print("Running QSA (Quadratic Symmetry Approximator) on test graphs")
    print(f"Using initialization method: {BEST_PARAMS.get('P0', 'barycenter')}")
    print(
        f"Using fixed point penalty c={BEST_PARAMS.get('c', 10.0):.2f} and max_iter={args.steps} with {args.restarts} restarts"
    )

    # If no arguments are provided or --all is specified, process all files
    if args.all:
        print("Processing all files in data/test directory")
        args.graph_type = None  # Process all graph types

    if args.file:
        if not os.path.exists(args.file):
            print(f"Error: File {args.file} does not exist")
            return
        graph_type = os.path.basename(os.path.dirname(args.file))
        all_files = {graph_type: [args.file]}
    else:
        all_files = get_all_test_files(args.graph_type)

    print(
        f"Found {sum(len(files) for files in all_files.values())} test files across {len(all_files)} graph types"
    )

    # Determine parallelism
    use_parallel = not args.no_parallel
    if use_parallel:
        num_cpus = available_cores(reserve=1)
        print(f"Using {num_cpus} CPU cores for parallel processing")
    else:
        print("Running in single-process mode (no parallelism)")

    # Collect tasks
    all_tasks = []
    file_results = {}

    for graph_type, file in shard_cells(all_files, args.num_tasks, args.task_index):
        try:
            with open(file, "rb") as f:
                data = pickle.load(f)
            num_graphs = len(data)
            print(f"  {file}: {num_graphs} graphs")

            for graph_idx in range(num_graphs):
                if args.index is not None and graph_idx != args.index:
                    continue
                if is_already_processed(file, graph_idx, graph_type, algorithm=ALGORITHM):
                    print(f"  Skipping already processed graph {graph_idx} in {file}")
                    continue
                all_tasks.append((file, graph_idx))
        except Exception as e:
            print(f"  Error loading {file}: {e}")
            traceback.print_exc()

    print(f"Scheduled {len(all_tasks)} total graph processing tasks")
    if not all_tasks:
        print("No tasks to run. Exiting.")
        return

    # Process graphs
    results = []
    file_results = {}

    if use_parallel and len(all_tasks) > 1:
        with multiprocessing.Pool(processes=num_cpus) as pool:
            process_args = [
                (file, idx, args.steps, args.restarts, 42 + idx, args.restart_workers)
                for file, idx in all_tasks
            ]

            # Create a progress bar for parallel processing
            with tqdm(
                total=len(all_tasks), desc="Processing graphs", unit="graph"
            ) as pbar:
                for result in pool.starmap(process_graph, process_args):
                    if result:
                        results.append(result)
                        if result["file"] not in file_results:
                            file_results[result["file"]] = []
                        file_results[result["file"]].append(result)
                    pbar.update(1)
    else:
        # Create a progress bar for sequential processing
        for file, idx in tqdm(all_tasks, desc="Processing graphs", unit="graph"):
            result = process_graph(
                file, idx, args.steps, args.restarts, 42 + idx, args.restart_workers
            )
            if result:
                results.append(result)
                if result["file"] not in file_results:
                    file_results[result["file"]] = []
                file_results[result["file"]].append(result)

    # Collect and save results
    print("\nCollecting results by file...")
    for file, file_result_list in file_results.items():
        if file_result_list:
            collect_results_for_file(file_result_list, algorithm=ALGORITHM)

    print(f"Processed {len(results)} graphs in total.")
    print("Done!")


if __name__ == "__main__":
    main()
