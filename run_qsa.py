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
from scipy.optimize import linear_sum_assignment

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

# Import utility functions
from src.utils.experiment_utils import (  # noqa: E402
    get_all_test_files,
    is_already_processed,
    collect_results_for_file,
    save_permutation_result,
    get_permutation_output_paths
)

# Import QSA algorithm
from src.qsa.opt import QSA  # noqa: E402

# List of initialization methods to try
INIT_METHODS = ["barycenter", "random_permutation", "random_doubly_stochastic"]

def process_graph(graph_file, graph_idx, steps, num_restarts=5, seed=42):
    """Process a single graph using QSA with different initialization methods.
    
    For each initialization method, we run the algorithm multiple times to get more robust results.
    """
    print(f"Processing {graph_file}, graph index {graph_idx} with {num_restarts} restarts for each init method")
    
    try:
        # Load graph
        with open(graph_file, 'rb') as f:
            graphs = pickle.load(f)
            A = graphs[graph_idx]
        
        # Extract info from filename
        graph_type = os.path.basename(os.path.dirname(graph_file))
        
        # Run QSA algorithm with different initialization methods
        total_start_time = time.time()
        n = A.shape[0]
        
        # Set the penalty parameter c for fixed points
        c = 10.0  # Penalty value for diagonal elements
        
        # For each initialization method, run multiple times
        all_scores = {}  # Dictionary: init_method -> list of scores
        all_perms = {}   # Dictionary: init_method -> list of permutations
        all_fixed_points = {}  # Dictionary: init_method -> list of fixed points counts
        all_times = {}   # Dictionary: init_method -> list of run times
        
        for init_method in INIT_METHODS:
            all_scores[init_method] = []
            all_perms[init_method] = []
            all_fixed_points[init_method] = []
            all_times[init_method] = []
            
            print(f"  Initialization method: {init_method}")
            
            for run_idx in range(num_restarts):
                run_seed = seed + run_idx  # Different seed for each run
                
                method_start_time = time.time()
                
                # Initialize the QSA solver
                qsa = QSA(
                    max_iter=steps,  # Maximum number of Frank-Wolfe iterations
                    tol=1e-8,        # Convergence tolerance
                    rng=run_seed,    # Random seed for reproducibility
                    verbose=False    # Don't show progress bar
                )
                
                # Solve the approximate symmetry problem
                result = qsa.solve(
                    A=A, 
                    c=c,
                    P0=init_method
                )
                
                # Extract the doubly stochastic matrix P
                P_ds = result["P"]
                
                # Convert to a permutation matrix using the Hungarian algorithm
                row_ind, col_ind = linear_sum_assignment(-P_ds)  # Negative for maximization
                
                # Create permutation matrix
                P = np.zeros((n, n))
                P[row_ind, col_ind] = 1
                
                # Convert permutation matrix to permutation vector
                perm_vector = col_ind  # The column indices give the permutation
                
                # Calculate symmetry score
                PAP = P @ A @ P.T
                symmetry_score = np.linalg.norm(A - PAP, ord="fro") ** 2 / (n * (n - 1))
                
                method_time = time.time() - method_start_time
                
                # Count fixed points
                num_fixed_points = sum(i == p for i, p in enumerate(perm_vector))
                
                # Store results
                all_scores[init_method].append(symmetry_score)
                all_perms[init_method].append(perm_vector)
                all_fixed_points[init_method].append(num_fixed_points)
                all_times[init_method].append(method_time)
                
                print(f"    Run {run_idx+1}/{num_restarts}: score={symmetry_score:.6f}, fixed_points={num_fixed_points}, time={method_time:.2f}s")
        
        # Find the best initialization method based on the average score
        best_avg_score = float('inf')
        
        for method in INIT_METHODS:
            avg_score = np.mean(all_scores[method])
            min_score = min(all_scores[method])
            max_score = max(all_scores[method])
            min_idx = np.argmin(all_scores[method])
            max_idx = np.argmax(all_scores[method])
            avg_fixed = np.mean(all_fixed_points[method])
            avg_time = np.mean(all_times[method])
            
            print(f"  {method} summary:")
            print(f"    Min score: {min_score:.6f} with {all_fixed_points[method][min_idx]} fixed points")
            print(f"    Avg score: {avg_score:.6f} with {avg_fixed:.1f} fixed points (avg)")
            print(f"    Max score: {max_score:.6f} with {all_fixed_points[method][max_idx]} fixed points")
            print(f"    Avg time: {avg_time:.2f}s")
            
            if avg_score < best_avg_score:
                best_avg_score = avg_score
                # best_method = method
        
        # Find the overall best permutation
        overall_best_score = float('inf')
        overall_best_perm = None
        overall_best_method = None
        overall_min_fixed_points = 0
        
        for method in INIT_METHODS:
            min_idx = np.argmin(all_scores[method])
            if all_scores[method][min_idx] < overall_best_score:
                overall_best_score = all_scores[method][min_idx]
                overall_best_perm = all_perms[method][min_idx]
                overall_best_method = method
                overall_min_fixed_points = all_fixed_points[method][min_idx]
        
        solution_time = time.time() - total_start_time
        
        print(f"  Overall best solution for graph {graph_idx} using {overall_best_method}: "
              f"score={overall_best_score:.6f}, fixed_points={overall_min_fixed_points}, "
              f"total_time={solution_time:.2f}s")
        
        # Gather all scores and fixed points across all methods
        all_method_scores = []
        all_method_fixed_points = []
        
        for method in INIT_METHODS:
            all_method_scores.extend(all_scores[method])
            all_method_fixed_points.extend(all_fixed_points[method])
        
        # Calculate overall min, median, max values
        overall_min_score = min(all_method_scores)
        overall_median_score = np.median(all_method_scores)
        overall_max_score = max(all_method_scores)
        
        # Find the exact median value index
        median_score_idx = np.argsort(all_method_scores)[len(all_method_scores) // 2]
        
        # Fixed points corresponding to min, median, max scores
        min_score_idx = np.argmin(all_method_scores)
        max_score_idx = np.argmax(all_method_scores)
        min_score_fixed_points = all_method_fixed_points[min_score_idx]
        median_score_fixed_points = all_method_fixed_points[median_score_idx]
        max_score_fixed_points = all_method_fixed_points[max_score_idx]
        
        print(f"  Summary for graph {graph_idx}:")
        print(f"    Min score: {overall_min_score:.4f} with {min_score_fixed_points} fixed points")
        print(f"    Median score: {overall_median_score:.4f} with {median_score_fixed_points} fixed points")
        print(f"    Max score: {overall_max_score:.4f} with {max_score_fixed_points} fixed points")
        print(f"    Total time: {solution_time:.2f}s")
        
        # Get output paths and save permutation
        _, _, _, pickle_base_name = get_permutation_output_paths(graph_file, graph_idx, graph_type, "qsa")
        
        # Collect all permutations and scores across all methods for saving
        all_permutations = []
        all_values = []
        all_fixed_points_list = []
        
        for method in INIT_METHODS:
            all_permutations.extend(all_perms[method])
            all_values.extend(all_scores[method])
            all_fixed_points_list.extend(all_fixed_points[method])
        
        # Save all permutations to the same CSV file
        csv_file = save_permutation_result(
            overall_best_perm, 
            graph_file, 
            graph_idx, 
            graph_type, 
            "qsa",
            all_permutations=all_permutations,
            all_values=all_values,
            all_fixed_points=all_fixed_points_list
        )
        
        print(f"  Saved all {len(all_permutations)} permutations to {csv_file}")
        
        # Create a list of all permutations to return
        all_perms_list = []
        run_idx = 0
        
        for method in INIT_METHODS:
            for i in range(len(all_perms[method])):
                perm_dict = {
                    'permutation': all_perms[method][i],
                    'value': all_scores[method][i],
                    'fixed_points': all_fixed_points[method][i],
                    'run': run_idx,
                    'init_method': method
                }
                all_perms_list.append(perm_dict)
                run_idx += 1
        
        return {
            'file': graph_file,
            'index': graph_idx,
            'permutation': overall_best_perm,
            'time': np.mean([np.mean(all_times[m]) for m in INIT_METHODS]),  # Average time per run
            'total_time': solution_time,
            'value': overall_best_score,
            'graph_type': graph_type,
            'base_name': pickle_base_name,
            'n_iter': steps,
            'fixed_points': overall_min_fixed_points,
            'init_method': overall_best_method,
            'min_value': overall_min_score,
            'median_value': overall_median_score,
            'max_value': overall_max_score,
            'min_value_fixed_points': min_score_fixed_points,
            'median_value_fixed_points': median_score_fixed_points,
            'max_value_fixed_points': max_score_fixed_points,
            'all_permutations': all_perms_list,  # Store all permutations and their metrics
            'num_restarts': num_restarts,
            'restarts': num_restarts,  # Total number of restarts across all methods
            'num_init_methods': len(INIT_METHODS),
        }
    
    except Exception as e:
        print(f"Error processing {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None

def main():
    """Process all test graphs with QSA algorithm."""
    
    parser = argparse.ArgumentParser(description="Run QSA algorithm on test graphs")
    parser.add_argument("--steps", type=int, default=30000, help="Maximum number of iterations (default: 30000)")
    parser.add_argument("--restarts", type=int, default=5, help="Number of times to run each initialization method (default: 5)")
    parser.add_argument("--graph-type", type=str, default="BA", help="Only process specific graph type (BA, ER, LRM_ER_rewired) (default: BA)")
    parser.add_argument("--file", type=str, help="Only process specific file (full path)")
    parser.add_argument("--index", type=int, help="Only process specific graph index")
    parser.add_argument("--parallel", action="store_true", help="Enable parallel processing")
    parser.add_argument("--all", action="store_true", help="Process all files in data/test directory")
    args = parser.parse_args()
    
    print("Running QSA (Quadratic Symmetry Approximator) on test graphs")
    print(f"Testing {len(INIT_METHODS)} initialization methods: {', '.join(INIT_METHODS)}")
    print(f"Using fixed point penalty c=10.0 and max_iter={args.steps} with {args.restarts} restarts per method")
    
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
    
    # Determine parallelism
    use_parallel = args.parallel
    if use_parallel:
        num_cpus = max(1, multiprocessing.cpu_count() - 1)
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
                with open(file, 'rb') as f:
                    data = pickle.load(f)
                num_graphs = len(data)
                print(f"  {file}: {num_graphs} graphs")
                
                for graph_idx in range(num_graphs):
                    if args.index is not None and graph_idx != args.index:
                        continue
                    if is_already_processed(file, graph_idx, graph_type, algorithm="qsa"):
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
            process_args = [(file, idx, args.steps, args.restarts, 42 + idx) for file, idx in all_tasks]
            
            # Create a progress bar for parallel processing
            with tqdm(total=len(all_tasks), desc="Processing graphs", unit="graph") as pbar:
                for result in pool.starmap(process_graph, process_args):
                    if result:
                        results.append(result)
                        if result['file'] not in file_results:
                            file_results[result['file']] = []
                        file_results[result['file']].append(result)
                    pbar.update(1)
    else:
        # Create a progress bar for sequential processing
        for file, idx in tqdm(all_tasks, desc="Processing graphs", unit="graph"):
            result = process_graph(file, idx, args.steps, args.restarts, 42 + idx)
            if result:
                results.append(result)
                if result['file'] not in file_results:
                    file_results[result['file']] = []
                file_results[result['file']].append(result)
    
    # Collect and save results
    print("\nCollecting results by file...")
    for file, file_result_list in file_results.items():
        if file_result_list:
            collect_results_for_file(file_result_list, algorithm="qsa")
    
    # Summary statistics by initialization method
    if results:
        init_methods = {}
        for result in results:
            method = result.get('init_method')
            if method not in init_methods:
                init_methods[method] = []
            init_methods[method].append(result['value'])
        
        print("\nInitialization method statistics:")
        print(f"{'Method':<25} {'Count':<10} {'Avg. Score':<15} {'Best Score':<15}")
        print("-" * 65)
        for method, scores in init_methods.items():
            print(f"{method:<25} {len(scores):<10} {np.mean(scores):<15.6f} {min(scores):<15.6f}")
    
    print(f"Processed {len(results)} graphs in total.")
    print("Done!")

if __name__ == "__main__":
    main()
