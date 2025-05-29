#!/usr/bin/env python3
"""
Run centrality-guided PSO algorithm on test graphs.
This script uses Particle Swarm Optimization with centrality-based guidance
to find approximate graph symmetries.
"""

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
    get_permutation_output_paths
)

# Import centrality-guided PSO algorithm
from src.pso.pso_centrality import optimize_multiple_runs  # noqa: E402

# Load optimized hyperparameters
HYPERPARAMS_PATH = os.path.join(PROJECT_ROOT, "hyperparameters/sa_centrality_hyperopt/best_params.pkl")
with open(HYPERPARAMS_PATH, 'rb') as f:
    BEST_PARAMS = pickle.load(f)
    
print(f"Loaded optimized hyperparameters: {BEST_PARAMS}")

def process_graph(graph_file, graph_idx, max_iter, n_runs, centrality_weight, seed=42):
    """Process a single graph using centrality-guided Particle Swarm Optimization."""
    print(f"Processing {graph_file}, graph index {graph_idx}")
    
    try:
        # Load graph
        with open(graph_file, 'rb') as f:
            graphs = pickle.load(f)
            A = graphs[graph_idx]
        
        # Extract info from filename
        graph_type = os.path.basename(os.path.dirname(graph_file))
        
        # Run centrality-guided PSO algorithm
        total_start_time = time.time()
        
        # Set up PSO parameters
        pso_params = {
            'n_particles': 30,
            'inertia_weight': 0.7,
            'cognitive_weight': 1.5,
            'social_weight': 1.5,
            'centrality_weight': centrality_weight,
            'centrality_division_constant': 1.0,
            'fixed_point_penalty': 10.0,
            'max_iter': max_iter,
            'patience': max(20, max_iter // 10),  # Early stopping patience
            'verbose': False
        }
        
        # Run PSO with multiple restarts
        permutation_matrix, value, fixed_points = optimize_multiple_runs(
            A, 
            n_runs=n_runs, 
            seed=seed,
            **pso_params
        )
        
        # Convert permutation matrix to permutation vector
        # Find the column index with 1 for each row
        permutation_vector = np.where(permutation_matrix == 1)[1]
        
        solution_time = time.time() - total_start_time
        
        print(f"  Solution found for graph {graph_idx} in {solution_time:.2f}s (value: {value:.4f}, fixed points: {fixed_points})")
        
        # Get output paths and save permutation
        _, _, _, pickle_base_name = get_permutation_output_paths(graph_file, graph_idx, graph_type, "pso_centrality")
        csv_file = save_permutation_result(permutation_vector, graph_file, graph_idx, graph_type, "pso_centrality")
        
        print(f"  Saved permutation to {csv_file}")
        
        return {
            'file': graph_file,
            'index': graph_idx,
            'permutation': permutation_vector,
            'time': solution_time,
            'total_time': solution_time,
            'value': value,
            'graph_type': graph_type,
            'base_name': pickle_base_name,
            'n_iter': max_iter,
            'fixed_points': fixed_points
        }
    
    except Exception as e:
        print(f"Error processing {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None

def main():
    """Process all test graphs with centrality-guided Particle Swarm Optimization."""
    parser = argparse.ArgumentParser(description="Run centrality-guided Particle Swarm Optimization on test graphs")
    parser.add_argument("--max-iter", type=int, default=200, 
                        help="Maximum number of PSO iterations (default: 200)")
    parser.add_argument("--n-runs", type=int, default=3, 
                        help="Number of independent PSO runs (default: 3)")
    parser.add_argument("--centrality-weight", type=float, default=0.5,
                        help="Weight of centrality guidance in the algorithm (default: 0.5)")
    parser.add_argument("--graph-type", type=str, 
                        help="Only process specific graph type (BA, ER, LRM_ER_rewired)")
    parser.add_argument("--file", type=str, 
                        help="Only process specific file (full path)")
    parser.add_argument("--index", type=int, 
                        help="Only process specific graph index")
    parser.add_argument("--no-parallel", action="store_true", 
                        help="Disable parallel processing")
    parser.add_argument("--all", action="store_true", 
                        help="Process all files in data/test directory")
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
    
    # Determine parallelism
    use_parallel = not args.no_parallel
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
                    if is_already_processed(file, graph_idx, graph_type, algorithm="pso_centrality"):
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
            process_args = [(file, idx, args.max_iter, args.n_runs, args.centrality_weight, 42 + idx) 
                           for file, idx in all_tasks]
            for result in pool.starmap(process_graph, process_args):
                if result:
                    results.append(result)
                    if result['file'] not in file_results:
                        file_results[result['file']] = []
                    file_results[result['file']].append(result)
    else:
        for file, idx in all_tasks:
            result = process_graph(file, idx, args.max_iter, args.n_runs, args.centrality_weight, 42 + idx)
            if result:
                results.append(result)
                if result['file'] not in file_results:
                    file_results[result['file']] = []
                file_results[result['file']].append(result)
    
    # Collect and save results
    print("\nCollecting results by file...")
    for file, file_result_list in file_results.items():
        if file_result_list:
            collect_results_for_file(file_result_list, algorithm="pso_centrality")
    
    print(f"Processed {len(results)} graphs in total.")
    print("Done!")

if __name__ == "__main__":
    main()
