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

def process_graph(graph_file, graph_idx, steps, seed=42):
    """Process a single graph using QSA with different initialization methods."""
    print(f"Processing {graph_file}, graph index {graph_idx}")
    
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
        
        best_score = float('inf')
        best_perm_vector = None
        best_init_method = None
        best_time = 0
        
        # Try each initialization method
        for init_method in INIT_METHODS:
            method_start_time = time.time()
            
            # Initialize the QSA solver
            qsa = QSA(
                max_iter=steps,  # Maximum number of Frank-Wolfe iterations
                tol=1e-8,        # Convergence tolerance
                rng=seed,        # Random seed for reproducibility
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
            
            print(f"  {init_method}: score={symmetry_score:.6f}, fixed_points={num_fixed_points}, time={method_time:.2f}s")
            
            # Keep track of the best solution
            if symmetry_score < best_score:
                best_score = symmetry_score
                best_perm_vector = perm_vector
                best_init_method = init_method
                best_time = method_time
        
        solution_time = time.time() - total_start_time
        
        # Count fixed points in the best solution
        num_fixed_points = sum(i == p for i, p in enumerate(best_perm_vector))
        
        print(f"  Best solution for graph {graph_idx} using {best_init_method}: "
              f"score={best_score:.6f}, fixed_points={num_fixed_points}, "
              f"method_time={best_time:.2f}s, total_time={solution_time:.2f}s")
        
        # Get output paths and save permutation
        _, _, _, pickle_base_name = get_permutation_output_paths(graph_file, graph_idx, graph_type, "qsa")
        csv_file = save_permutation_result(best_perm_vector, graph_file, graph_idx, graph_type, "qsa")
        
        print(f"  Saved permutation to {csv_file}")
        
        return {
            'file': graph_file,
            'index': graph_idx,
            'permutation': best_perm_vector,
            'time': best_time,
            'total_time': solution_time,
            'value': best_score,
            'graph_type': graph_type,
            'base_name': pickle_base_name,
            'n_iter': steps,
            'fixed_points': num_fixed_points,
            'init_method': best_init_method
        }
    
    except Exception as e:
        print(f"Error processing {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None

def main():
    """Process all test graphs with QSA algorithm."""
    
    parser = argparse.ArgumentParser(description="Run QSA algorithm on test graphs")
    parser.add_argument("--steps", type=int, default=30000, help="Maximum number of iterations (default: 30000)")
    parser.add_argument("--graph-type", type=str, help="Only process specific graph type (BA, ER, LRM_ER_rewired)")
    parser.add_argument("--file", type=str, help="Only process specific file (full path)")
    parser.add_argument("--index", type=int, help="Only process specific graph index")
    parser.add_argument("--parallel", action="store_true", help="Enable parallel processing")
    parser.add_argument("--all", action="store_true", help="Process all files in data/test directory")
    args = parser.parse_args()
    
    print("Running QSA (Quadratic Symmetry Approximator) on test graphs")
    print(f"Testing {len(INIT_METHODS)} initialization methods: {', '.join(INIT_METHODS)}")
    print(f"Using fixed point penalty c=10.0 and max_iter={args.steps}")
    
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
            process_args = [(file, idx, args.steps, 42 + idx) for file, idx in all_tasks]
            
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
            result = process_graph(file, idx, args.steps, 42 + idx)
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
