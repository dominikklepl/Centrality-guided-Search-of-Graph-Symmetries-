#!/usr/bin/env python3

import os
import sys
import pickle
import numpy as np
import time
import argparse
import traceback
import multiprocessing
from tqdm import tqdm
import io
import contextlib
from concurrent.futures import ProcessPoolExecutor, as_completed

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

# The tuned configuration reaches the GA through the environment, and both
# params.py and fitness.py read it at import time, so this must run BEFORE the
# import below -- see src/utils/ga_params.py.
from src.utils.ga_params import apply_tuned_ga_params  # noqa: E402

apply_tuned_ga_params("ga_cg")

# Import utility functions and genetic algorithm
from src.genetic_algorithm.genetic import islands, k as NUM_ISLANDS  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402
from src.utils.experiment_utils import (  # noqa: E402
    get_all_test_files,
    is_already_processed,
    collect_results_for_file,
    save_permutation_result,
    get_permutation_output_paths
)

def restart_workers(num_restarts):
    """How many restarts to run at once.

    Each restart calls islands(), which opens its own pool of NUM_ISLANDS
    workers, so the true core cost is restarts x NUM_ISLANDS. Budget against
    that rather than against the restart count, and take the core count from
    $NCPUS -- cpu_count() reports 64 on umbriel whatever the job asked for.
    """
    return max(1, min(num_restarts, available_cores() // NUM_ISLANDS))


def run_single_restart(args):
    """Run a single restart of the genetic algorithm with centrality guidance.
    
    This function is designed to be used with ProcessPoolExecutor for parallel processing.
    
    Args:
        args (tuple): (graph_file, graph_idx, run_idx, base_seed, verbose)
    
    Returns:
        dict: Result of a single restart including score, permutation, time, etc.
    """
    graph_file, graph_idx, run_idx, base_seed, verbose = args
    run_seed = base_seed + run_idx
    
    try:
        # Capture stdout to silence the genetic algorithm
        if not verbose:
            f = io.StringIO()
            with contextlib.redirect_stdout(f):
                # Run the genetic algorithm
                run_start_time = time.time()
                solution_time, permutation = islands(graph_file, graph_idx, np.random.default_rng(run_seed))
                run_time = time.time() - run_start_time
        else:
            # Run with normal output
            print(f"  Run {run_idx+1}: seed={run_seed}")
            run_start_time = time.time()
            solution_time, permutation = islands(graph_file, graph_idx, np.random.default_rng(run_seed))
            run_time = time.time() - run_start_time
        
        # Load graph to compute symmetry value
        with open(graph_file, 'rb') as f:
            graphs = pickle.load(f)
            A = graphs[graph_idx]
        
        # Compute symmetry value using Frobenius norm
        N = A.shape[0]
        P = np.zeros((N, N))
        P[np.arange(N), permutation] = 1
        PAP = P @ A @ P.T
        value = np.linalg.norm(A - PAP, ord="fro") ** 2 / (N * (N - 1))
        
        # Count fixed points (nodes that remain in the same position)
        num_fixed_points = sum(i == p for i, p in enumerate(permutation))
        
        # Return the results from this restart
        return {
            'permutation': permutation,
            'value': value,
            'fixed_points': num_fixed_points,
            'time': run_time,
            'solution_time': solution_time,
            'run_idx': run_idx,
            'seed': run_seed
        }
    
    except Exception as e:
        print(f"Error in restart {run_idx} (seed {run_seed}) for {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None

def process_graph(graph_file, graph_idx, num_restarts=3, seed=42, verbose=False, parallel=False):
    """Process a single graph using genetic algorithm search with centrality guidance.
    
    Run the algorithm multiple times to get more robust results.
    """
    if verbose:
        print(f"Processing {graph_file}, graph index {graph_idx} with {num_restarts} restarts")
    
    try:
        # Extract info from filename
        graph_type = os.path.basename(os.path.dirname(graph_file))
        
        # For multiple restarts
        all_scores = []  # List of symmetry scores
        all_perms = []   # List of permutations
        all_fixed_points = []  # List of fixed points counts
        all_times = []   # List of run times
        all_solution_times = []  # List of solution times
        
        # Run multiple times with different seeds
        total_start_time = time.time()
        
        if parallel and num_restarts > 1:
            # Prepare arguments for parallel execution
            restart_args = [(graph_file, graph_idx, run_idx, seed, verbose) for run_idx in range(num_restarts)]
            
            # Use ProcessPoolExecutor for parallel processing
            max_workers = restart_workers(num_restarts)
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                # Submit all tasks
                futures = [executor.submit(run_single_restart, args) for args in restart_args]
                
                # Process results as they complete
                for future in tqdm(as_completed(futures), total=num_restarts, desc="Running restarts", disable=not verbose):
                    result = future.result()
                    if result:
                        all_perms.append(result['permutation'])
                        all_scores.append(result['value'])
                        all_fixed_points.append(result['fixed_points'])
                        all_times.append(result['time'])
                        all_solution_times.append(result['solution_time'])
                        
                        if verbose:
                            run_idx = result['run_idx']
                            print(f"    Run {run_idx+1}/{num_restarts}: Score: {result['value']:.6f}, "
                                  f"fixed points: {result['fixed_points']}, time: {result['time']:.2f}s")
        else:
            # Sequential processing
            for run_idx in range(num_restarts):
                result = run_single_restart((graph_file, graph_idx, run_idx, seed, verbose))
                if result:
                    all_perms.append(result['permutation'])
                    all_scores.append(result['value'])
                    all_fixed_points.append(result['fixed_points'])
                    all_times.append(result['time'])
                    all_solution_times.append(result['solution_time'])
                    
                    if verbose:
                        print(f"    Run {run_idx+1}/{num_restarts}: Score: {result['value']:.6f}, "
                              f"fixed points: {result['fixed_points']}, time: {result['time']:.2f}s")
        
        total_time = time.time() - total_start_time
        
        # Find the best permutation (minimum score)
        best_idx = np.argmin(all_scores)
        best_perm = all_perms[best_idx]
        best_score = all_scores[best_idx]
        best_fixed_points = all_fixed_points[best_idx]
        
        # Calculate median and max values
        median_idx = np.argsort(all_scores)[len(all_scores) // 2]
        max_idx = np.argmax(all_scores)
        
        median_score = all_scores[median_idx]
        max_score = all_scores[max_idx]
        
        median_fixed_points = all_fixed_points[median_idx]
        max_fixed_points = all_fixed_points[max_idx]
        
        if verbose:
            print(f"  Summary for graph {graph_idx}:")
            print(f"    Min score: {best_score:.6f} with {best_fixed_points} fixed points")
            print(f"    Median score: {median_score:.6f} with {median_fixed_points} fixed points")
            print(f"    Max score: {max_score:.6f} with {max_fixed_points} fixed points")
            print(f"    Total time: {total_time:.2f}s")
        
        # Get output paths and save permutation
        _, _, _, pickle_base_name = get_permutation_output_paths(graph_file, graph_idx, graph_type, "GA-CG")
        csv_file = save_permutation_result(
            best_perm, 
            graph_file, 
            graph_idx, 
            graph_type, 
            "GA-CG",
            all_permutations=all_perms,
            all_values=all_scores,
            all_fixed_points=all_fixed_points
        )
        
        if verbose:
            print(f"  Saved all {len(all_perms)} permutations to {csv_file}")
        
        # Create a list of all permutations to return
        all_perms_list = []
        for i in range(len(all_perms)):
            perm_dict = {
                'permutation': all_perms[i],
                'value': all_scores[i],
                'fixed_points': all_fixed_points[i],
                'run': i,
            }
            all_perms_list.append(perm_dict)
        
        # Return the result for later collection
        return {
            'file': graph_file,
            'index': graph_idx,
            'permutation': best_perm,
            'time': np.mean(all_solution_times),  # Average time per run
            'total_time': total_time,
            'value': best_score,
            'graph_type': graph_type,
            'base_name': pickle_base_name,
            'n_iter': 1,  # GA doesn't use n_iter like random search
            'fixed_points': best_fixed_points,
            'min_value': best_score,
            'median_value': median_score,
            'max_value': max_score,
            'min_value_fixed_points': best_fixed_points,
            'median_value_fixed_points': median_fixed_points,
            'max_value_fixed_points': max_fixed_points,
            'all_permutations': all_perms_list,  # Store all permutations and their metrics
            'num_restarts': num_restarts,
            'restarts': num_restarts,
        }
    
    except Exception as e:
        print(f"Error processing {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None

def main():
    """Process all test graphs with genetic algorithm search."""
    parser = argparse.ArgumentParser(description="Run genetic algorithm search on test graphs")
    parser.add_argument("--graph-type", type=str, help="Only process specific graph type (BA, ER, LRM_ER_rewired)")
    parser.add_argument("--file", type=str, help="Only process specific file (full path)")
    parser.add_argument("--index", type=int, help="Only process specific graph index (within every file)")
    parser.add_argument("--num-tasks", type=int, default=1,
                        help="Split the whole workload into this many shards (for PBS array jobs)")
    parser.add_argument("--task-index", type=int, default=0,
                        help="Which shard this process runs, 0-based (see --num-tasks)")
    parser.add_argument("--all", action="store_true", help="Process all files in data/test directory")
    parser.add_argument("--verbose", action="store_true", help="Display detailed output from the genetic algorithm")
    parser.add_argument("--restarts", type=int, default=3, help="Number of times to run the algorithm (default: 3)")
    parser.add_argument("--parallel", action="store_true", help="Enable parallel processing for multiple restarts")
    args = parser.parse_args()

    if not 0 <= args.task_index < args.num_tasks:
        parser.error(f"--task-index must be in [0, {args.num_tasks}) for --num-tasks {args.num_tasks}")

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
    
    print(f"Found {sum(len(files) for files in all_files.values())} test files across {len(all_files)} graph types")
    
    # Collect tasks
    all_tasks = []
    file_results = {}

    # Global position of each *file* across all graph types. Sharding is by cell
    # rather than by graph, and by this counter rather than by the position in
    # all_tasks, so a cell always belongs to the same shard no matter how many
    # graphs earlier jobs already finished.
    #
    # Cell, not graph, because `collect_results_for_file` writes the cell's
    # `{algo}_time_{stem}.csv` from the graphs *this invocation* ran, and
    # `collect_results.py` takes its rows from that timing file -- so two shards
    # splitting one cell would each write a 1/NUM_TASKS timing file over the
    # other's, and the collected table would hold a fraction of the cell.
    global_pos = 0

    for graph_type, files in sorted(all_files.items()):
        print(f"Scheduling {graph_type} graphs...")
        for file in sorted(files):
            pos, global_pos = global_pos, global_pos + 1
            if args.num_tasks > 1 and pos % args.num_tasks != args.task_index:
                continue
            try:
                with open(file, 'rb') as f:
                    data = pickle.load(f)
                num_graphs = len(data)
                print(f"  {file}: {num_graphs} graphs")

                for graph_idx in range(num_graphs):
                    if args.index is not None and graph_idx != args.index:
                        continue
                    if is_already_processed(file, graph_idx, graph_type, algorithm="GA-CG"):
                        print(f"  Skipping already processed graph {graph_idx} in {file}")
                        continue
                    all_tasks.append((file, graph_idx))
            except Exception as e:
                print(f"  Error loading {file}: {e}")
                traceback.print_exc()

    if args.num_tasks > 1:
        print(f"Shard {args.task_index}/{args.num_tasks} of {global_pos} cells")

    print(f"Scheduled {len(all_tasks)} total graph processing tasks")
    if not all_tasks:
        print("No tasks to run. Exiting.")
        return
    
    # Process graphs
    results = []
    file_results = {}
    
    # No parallelization as GA uses multiprocessing internally
    print("Running in single-process mode (GA uses parallelization internally)")
    print(f"Using {args.restarts} restarts per graph for more robust results")
    if args.parallel:
        print(f"Parallel processing for restarts enabled (max workers: {restart_workers(args.restarts)})")
    
    for file, idx in tqdm(all_tasks, desc="Processing graphs", unit="graph", disable=args.verbose):
        result = process_graph(file, idx, num_restarts=args.restarts, seed=42 + idx, verbose=args.verbose, parallel=args.parallel)
        if result:
            results.append(result)
            if result['file'] not in file_results:
                file_results[result['file']] = []
            file_results[result['file']].append(result)
    
    # Collect and save results
    print("\nCollecting results by file...")
    for file, file_result_list in file_results.items():
        if file_result_list:
            collect_results_for_file(file_result_list, algorithm="GA-CG")
    
    print(f"Processed {len(results)} graphs in total.")
    print("Done!")

if __name__ == "__main__":
    main()
