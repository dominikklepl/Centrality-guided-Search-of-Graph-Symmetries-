#!/usr/bin/env python3

import os
import sys
import pickle
import numpy as np
import time
import argparse
import multiprocessing
import traceback

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

# Import utility functions
from src.utils.experiment_utils import (  # noqa: E402
    get_all_test_files,
    is_already_processed,
    collect_results_for_file,
    save_permutation_result,
    get_permutation_output_paths,
)
from src.utils.cluster import available_cores  # noqa: E402


def random_permutation_search(A, n_iter, rng):
    """Search for a permutation that minimizes the graph's symmetry value but avoids too many fixed points.

    Args:
        A: numpy array, adjacency matrix of the graph
        n_iter: int, number of random permutations to try
        rng: numpy.random.Generator, random number generator

    Returns:
        best_perm: numpy array, best permutation found
        best_value: float, best symmetry value found
        fixed_points: int, number of fixed points in best permutation
    """
    N = A.shape[0]
    best_value = float("inf")
    best_perm = None
    fixed_points = 0

    start_time = time.time()

    for _ in range(n_iter):
        # Generate random permutation
        perm = rng.permutation(N)

        # Apply permutation to adjacency matrix
        P = np.zeros((N, N))
        P[np.arange(N), perm] = 1
        PAP = P @ A @ P.T

        # Calculate symmetry value (Frobenius norm of difference)
        value = np.linalg.norm(A - PAP, ord="fro") ** 2 / (N * (N - 1))

        # Count fixed points
        current_fixed_points = sum(i == p for i, p in enumerate(perm))

        # Avoid too many fixed points
        if current_fixed_points > N // 2:
            value += 1e6  # Penalize solutions with too many fixed points

        if value < best_value:
            best_value = value
            best_perm = perm.copy()
            fixed_points = current_fixed_points

    time_taken = time.time() - start_time
    return best_perm, best_value, fixed_points, time_taken


def optimize_multiple_runs(A, n_iter, n_runs, seed):
    """Run multiple iterations of random search and return the best result.

    Args:
        A: numpy array, adjacency matrix of the graph
        n_iter: int, number of random permutations per run
        n_runs: int, number of independent runs
        seed: int, random seed

    Returns:
        A tuple containing:
        - best_permutation: numpy array, best permutation found across all runs
        - best_value: float, best symmetry value found
        - best_fixed_points: int, number of fixed points in best permutation
        - all_values: list of float, all values found in each run
        - all_fixed_points: list of int, all fixed points counts found
        - all_run_times: list of float, time taken for each run
        - median_value: float, median symmetry value across all runs
        - median_value_fixed_points: int, fixed points in median solution
        - max_value_fixed_points: int, fixed points in worst solution
    """
    all_permutations = []
    all_values = []
    all_fixed_points = []
    all_run_times = []

    for i in range(n_runs):
        run_seed = seed + i  # Use different seed for each run
        rng = np.random.default_rng(run_seed)

        permutation, value, fixed_points, run_time = random_permutation_search(
            A, n_iter, rng
        )

        all_permutations.append(permutation)
        all_values.append(value)
        all_fixed_points.append(fixed_points)
        all_run_times.append(run_time)

        print(
            f"  Run {i + 1}/{n_runs}: value={value:.4f}, fixed points={fixed_points}, time={run_time:.2f}s"
        )

    # Calculate all statistics
    min_idx = np.argmin(all_values)
    max_idx = np.argmax(all_values)
    median_value = np.median(all_values)
    median_value_idx = np.argsort(all_values)[len(all_values) // 2]

    # Best permutation stats
    best_permutation = all_permutations[min_idx]
    best_value = all_values[min_idx]
    best_fixed_points = all_fixed_points[min_idx]

    # Get the fixed points for min, median, max values
    min_value_fixed_points = all_fixed_points[min_idx]
    median_value_fixed_points = all_fixed_points[median_value_idx]
    max_value_fixed_points = all_fixed_points[max_idx]

    return (
        best_permutation,
        best_value,
        best_fixed_points,
        all_permutations,
        all_fixed_points,
        all_run_times,
        median_value,
        median_value_fixed_points,
        max_value_fixed_points,
        min_value_fixed_points,
    )


def process_graph(graph_file, graph_idx, n_iter, num_restarts=5, seed=42):
    """Process a single graph using random search with multiple restarts."""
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

        # Run multiple random searches
        total_start_time = time.time()
        (
            best_permutation,
            best_value,
            best_fixed_points,
            all_permutations,
            all_fixed_points,
            all_run_times,
            median_value,
            median_value_fixed_points,
            max_value_fixed_points,
            min_value_fixed_points,
        ) = optimize_multiple_runs(A, n_iter, num_restarts, seed)
        total_time = time.time() - total_start_time

        # Recalculate all values (search always minimizes, so max value needs separate calculation)
        all_values = []
        for perm in all_permutations:
            # Convert permutation to permutation matrix
            N = A.shape[0]
            P = np.zeros((N, N))
            P[np.arange(N), perm] = 1
            PAP = P @ A @ P.T
            value = np.linalg.norm(A - PAP, ord="fro") ** 2 / (N * (N - 1))
            all_values.append(value)
        max_value = max(all_values)

        print(f"  Summary for graph {graph_idx}:")
        print(f"    Min value: {best_value:.4f} with {best_fixed_points} fixed points")
        print(
            f"    Median value: {median_value:.4f} with {median_value_fixed_points} fixed points"
        )
        print(
            f"    Max value: {max_value:.4f} with {max_value_fixed_points} fixed points"
        )
        print(f"    Total time: {total_time:.2f}s")

        # Get output paths
        _, _, _, pickle_base_name = get_permutation_output_paths(
            graph_file, graph_idx, graph_type, "random"
        )

        # Save results
        csv_file = save_permutation_result(
            best_permutation,
            graph_file,
            graph_idx,
            graph_type,
            "random",
            all_permutations=all_permutations,
            all_values=all_values,
            all_fixed_points=all_fixed_points,
        )

        print(f"  Saved all {num_restarts} permutations to {csv_file}")

        # Create a list of all permutations
        all_perms = []
        for i in range(num_restarts):
            perm_dict = {
                "permutation": all_permutations[i],
                "value": all_values[i],
                "fixed_points": all_fixed_points[i],
                "run": i,
            }
            all_perms.append(perm_dict)

        return {
            "file": graph_file,
            "index": graph_idx,
            "permutation": best_permutation,  # Best permutation
            "time": np.mean(all_run_times),  # Average runtime per run
            "total_time": total_time,  # Total time for all runs
            "value": best_value,  # Best value
            "graph_type": graph_type,
            "base_name": pickle_base_name,
            "n_iter": n_iter,
            "fixed_points": best_fixed_points,
            "all_permutations": all_perms,  # Store all permutations and their metrics
            "median_value": median_value,
            "max_value": max_value,
            "min_value_fixed_points": best_fixed_points,
            "median_value_fixed_points": median_value_fixed_points,
            "max_value_fixed_points": max_value_fixed_points,
            "restarts": num_restarts,
        }

    except Exception as e:
        print(f"Error processing {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None


def main():
    """Process all test graphs with random search."""
    parser = argparse.ArgumentParser(
        description="Run random permutation search on test graphs"
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=10000,
        help="Number of random permutations to try (default: 30000)",
    )
    parser.add_argument(
        "--graph-type",
        type=str,
        help="Only process specific graph type (BA, ER, LRM_ER_rewired)",
    )
    parser.add_argument(
        "--file",
        type=str,
        help="Only process specific file (full path). If not provided, processes all files of given graph-type",
    )
    parser.add_argument(
        "--index",
        type=int,
        help="Only process specific graph index. If not provided, processes all graphs in the file",
    )
    parser.add_argument(
        "--no-parallel", action="store_true", help="Disable parallel processing"
    )
    # Accepted for symmetry with the other runners, which take --all to mean
    # "process every file under data/test". That is already this script's default,
    # so the flag only has to be recognised; pbs/run_method.pbs passes it to every
    # runner it drives.
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all files in data/test (the default behaviour)",
    )
    parser.add_argument(
        "--restarts",
        type=int,
        default=5,
        help="Number of times to run the algorithm with different seeds (default: 5)",
    )
    args = parser.parse_args()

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
        # cpu_count() reports 64 on umbriel whatever the job asked for; see
        # src.utils.cluster.available_cores.
        num_cpus = available_cores(reserve=1)
        print(f"Using {num_cpus} CPU cores for parallel processing")
    else:
        print("Running in single-process mode (no parallelism)")

    # Collect tasks
    all_tasks = []
    file_results = {}

    for graph_type, files in all_files.items():
        print(f"Scheduling {graph_type} graphs...")
        for file in files:
            try:
                with open(file, "rb") as f:
                    data = pickle.load(f)
                num_graphs = len(data)
                print(f"  {file}: {num_graphs} graphs")

                for graph_idx in range(num_graphs):
                    if args.index is not None and graph_idx != args.index:
                        continue
                    if is_already_processed(
                        file, graph_idx, graph_type, algorithm="random"
                    ):
                        print(
                            f"  Skipping already processed graph {graph_idx} in {file}"
                        )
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
                (file, idx, args.n_iter, args.restarts, 42 + idx)
                for file, idx in all_tasks
            ]
            for result in pool.starmap(process_graph, process_args):
                if result:
                    results.append(result)
                    if result["file"] not in file_results:
                        file_results[result["file"]] = []
                    file_results[result["file"]].append(result)
    else:
        for file, idx in all_tasks:
            result = process_graph(file, idx, args.n_iter, args.restarts, 42 + idx)
            if result:
                results.append(result)
                if result["file"] not in file_results:
                    file_results[result["file"]] = []
                file_results[result["file"]].append(result)

    # Collect and save results
    print("\nCollecting results by file...")
    for file, file_result_list in file_results.items():
        if file_result_list:
            collect_results_for_file(file_result_list, algorithm="random")

    print(f"Processed {len(results)} graphs in total.")
    print("Done!")


if __name__ == "__main__":
    main()
