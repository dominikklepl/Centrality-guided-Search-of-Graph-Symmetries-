#!/usr/bin/env python3

import os
import sys
import pickle
import numpy as np
import time
import argparse
import traceback

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

# Import utility functions and genetic algorithm
from src.genetic_algorithm.genetic import islands  # noqa: E402
from src.utils.experiment_utils import (  # noqa: E402
    get_all_test_files,
    is_already_processed,
    collect_results_for_file,
    save_permutation_result,
    get_permutation_output_paths
)

def process_graph(graph_file, graph_idx, seed=42):
    """Process a single graph using genetic algorithm search."""
    print(f"Processing {graph_file}, graph index {graph_idx}")
    
    try:
        # Extract info from filename
        graph_type = os.path.basename(os.path.dirname(graph_file))
        
        # Run the genetic algorithm
        # Note: islands function loads the file and graph internally
        total_start_time = time.time()
        solution_time, permutation = islands(graph_file, graph_idx, np.random.default_rng(seed))
        total_time = time.time() - total_start_time
        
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
        
        print(f"  Solution found for graph {graph_idx} in {solution_time:.2f}s (value: {value:.4f}, fixed points: {num_fixed_points})")
        
        # Get output paths and save permutation
        _, _, _, pickle_base_name = get_permutation_output_paths(graph_file, graph_idx, graph_type, "GA")
        csv_file = save_permutation_result(permutation, graph_file, graph_idx, graph_type, "GA")
        
        print(f"  Saved permutation to {csv_file}")
        
        # Return the result for later collection
        return {
            'file': graph_file,
            'index': graph_idx,
            'permutation': permutation,
            'time': solution_time,
            'total_time': total_time,
            'value': value,  # Using the recomputed symmetry value
            'graph_type': graph_type,
            'base_name': pickle_base_name,
            'n_iter': 1,  # GA doesn't use n_iter like random search
            'fixed_points': num_fixed_points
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
    parser.add_argument("--index", type=int, help="Only process specific graph index")
    parser.add_argument("--all", action="store_true", help="Process all files in data/test directory")
    args = parser.parse_args()
    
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
                    if is_already_processed(file, graph_idx, graph_type, algorithm="GA"):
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
    
    # No parallelization as GA uses multiprocessing internally
    print("Running in single-process mode (GA uses parallelization internally)")
    for file, idx in all_tasks:
        result = process_graph(file, idx, 42 + idx)
        if result:
            results.append(result)
            if result['file'] not in file_results:
                file_results[result['file']] = []
            file_results[result['file']].append(result)
    
    # Collect and save results
    print("\nCollecting results by file...")
    for file, file_result_list in file_results.items():
        if file_result_list:
            collect_results_for_file(file_result_list, algorithm="GA")
    
    print(f"Processed {len(results)} graphs in total.")
    print("Done!")

if __name__ == "__main__":
    main()
