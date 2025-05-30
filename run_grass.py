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
    get_all_test_files,
    is_already_processed,
    collect_results_for_file,
    save_permutation_result,
    get_permutation_output_paths
)

# Import GRASS algorithm
from src.grass.opt import GRASS, multi_restart  # noqa: E402

# Load optimized hyperparameters for different node sizes
HYPERPARAMS_DIR = os.path.join(PROJECT_ROOT, "hyperparameters/grass_hyperopt")
ALL_PARAMS_PATH = os.path.join(HYPERPARAMS_DIR, "all_best_params.pkl")

try:
    # Try to load the combined parameters file first
    with open(ALL_PARAMS_PATH, 'rb') as f:
        SIZE_SPECIFIC_PARAMS = pickle.load(f)
    print(f"Loaded size-specific hyperparameters for node sizes: {list(SIZE_SPECIFIC_PARAMS.keys())}")
except (FileNotFoundError, EOFError):
    # If that fails, try to load individual files
    SIZE_SPECIFIC_PARAMS = {}
    for size in [20, 50, 100]:
        try:
            params_path = os.path.join(HYPERPARAMS_DIR, f"best_params_nodes{size}.pkl")
            with open(params_path, 'rb') as f:
                SIZE_SPECIFIC_PARAMS[size] = pickle.load(f)
            print(f"Loaded hyperparameters for {size} nodes")
        except (FileNotFoundError, EOFError):
            print(f"Warning: Could not load hyperparameters for {size} nodes")

# If we couldn't load any size-specific parameters, fall back to the old method
if not SIZE_SPECIFIC_PARAMS:
    print("Warning: No size-specific parameters found, falling back to default parameters")
    HYPERPARAMS_PATH = os.path.join(HYPERPARAMS_DIR, "best_params.pkl")
    try:
        with open(HYPERPARAMS_PATH, 'rb') as f:
            DEFAULT_PARAMS = pickle.load(f)
        SIZE_SPECIFIC_PARAMS = {20: DEFAULT_PARAMS, 50: DEFAULT_PARAMS, 100: DEFAULT_PARAMS}
    except (FileNotFoundError, EOFError):
        print("Warning: Could not load default parameters either, using hardcoded defaults")
        DEFAULT_PARAMS = {}
        SIZE_SPECIFIC_PARAMS = {20: DEFAULT_PARAMS, 50: DEFAULT_PARAMS, 100: DEFAULT_PARAMS}

# Function to get the best hyperparameters for a given graph size
def get_best_params_for_size(n_nodes):
    """Select the appropriate hyperparameters for a graph with n_nodes."""
    if n_nodes <= 35:
        return SIZE_SPECIFIC_PARAMS.get(20, {})
    elif n_nodes <= 75:
        return SIZE_SPECIFIC_PARAMS.get(50, {})
    else:
        return SIZE_SPECIFIC_PARAMS.get(100, {})

# We'll configure the parameters for each graph individually in the process_graph function

def process_graph(graph_file, graph_idx, steps, num_restarts=3, seed=42):
    """Process a single graph using GRASS."""
    print(f"Processing {graph_file}, graph index {graph_idx}")
    
    try:
        # Load graph
        with open(graph_file, 'rb') as f:
            graphs = pickle.load(f)
            A = graphs[graph_idx]
        
        # Get graph size to determine which hyperparameters to use
        n_nodes = A.shape[0]
        params = get_best_params_for_size(n_nodes)
        
        print(f"  Using hyperparameters optimized for graph size {n_nodes} nodes")
        
        # Extract parameter values
        m_param = params.get("m_float", 10) if params.get("m_is_ratio", True) else int(params.get("m_int", 10))
        gamma = params.get("gamma", 0.1) if params.get("constrain_dstoch", True) else 0.0
        lambda_l2 = params.get("lambda_l2", 0.01) if params.get("constrain_l2", True) else 0.0
        lambda_ortho = params.get("lambda_ortho", 0.01) if params.get("constrain_ortho", True) else 0.0
        scheduler_factor = params.get("scheduler_factor", 0.1) if params.get("use_scheduler", True) else None
        
        # Create configuration for this specific graph
        config = {
            "m": m_param,
            "gamma": gamma,
            "learning_rate": params.get("learning_rate", 0.01),
            "fixed_point_penalty_weight": params.get("fixed_point_penalty_weight", 100.0),
            "beta": params.get("beta", 0.1),
            "eval_mode": params.get("eval_mode", "hungarian"),
            "lambda_l2": lambda_l2,
            "lambda_ortho": lambda_ortho,
            "scheduler_factor": scheduler_factor,
            "scheduler_patience": params.get("scheduler_patience", 10) if params.get("use_scheduler", True) else 100,
        }
        
        # Extract info from filename
        graph_type = os.path.basename(os.path.dirname(graph_file))
        
        # Run GRASS algorithm
        total_start_time = time.time()
        
        # Initialize GRASS optimizer with size-specific hyperparameters
        optimizer = GRASS(
            A=A,
            use_GPU=False,
            max_iter=30000,
            early_stopping_patience=50,
            **config
        )
        
        # Run optimization with multiple restarts for better results
        permutation, value, _ = multi_restart(
            optimizer=optimizer,
            num_restarts=num_restarts,
            verbose=False,
            seed=seed
        )
        
        solution_time = time.time() - total_start_time
        
        # Count fixed points (nodes that remain in the same position)
        perm_vector = np.argmax(permutation, axis=1)
        num_fixed_points = sum(i == p for i, p in enumerate(perm_vector))
        
        print(f"  Solution found for graph {graph_idx} in {solution_time:.2f}s (value: {value:.4f}, fixed points: {num_fixed_points})")
        
        # Get output paths and save permutation
        _, _, _, pickle_base_name = get_permutation_output_paths(graph_file, graph_idx, graph_type, "grass")
        csv_file = save_permutation_result(perm_vector, graph_file, graph_idx, graph_type, "grass")
        
        print(f"  Saved permutation to {csv_file}")
        
        return {
            'file': graph_file,
            'index': graph_idx,
            'permutation': perm_vector,
            'time': solution_time,
            'total_time': solution_time,
            'value': value,
            'graph_type': graph_type,
            'base_name': pickle_base_name,
            'n_iter': steps,
            'fixed_points': num_fixed_points,
        }
    
    except Exception as e:
        print(f"Error processing {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None

def main():
    """Process all test graphs with GRASS algorithm."""
    parser = argparse.ArgumentParser(description="Run GRASS algorithm on test graphs")
    parser.add_argument("--steps", type=int, default=30000, help="Maximum number of iterations (default: 30000)")
    parser.add_argument("--graph-type", type=str, help="Only process specific graph type (BA, ER, LRM_ER_rewired)")
    parser.add_argument("--file", type=str, help="Only process specific file (full path)")
    parser.add_argument("--index", type=int, help="Only process specific graph index")
    parser.add_argument("--parallel", action="store_true", help="Enable parallel processing (default: off due to GRASS being computationally heavy)")
    parser.add_argument("--all", action="store_true", help="Process all files in data/test directory")
    parser.add_argument("--restarts", type=int, default=5, help="Number of random restarts (default: 5)")
    args = parser.parse_args()
    
    print("Using size-specific hyperparameters from: " + HYPERPARAMS_DIR)
    print(f"Available node sizes: {list(SIZE_SPECIFIC_PARAMS.keys())}")
    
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
                    if is_already_processed(file, graph_idx, graph_type, algorithm="grass"):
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
            collect_results_for_file(file_result_list, algorithm="grass")
    
    print(f"Processed {len(results)} graphs in total.")
    print("Done!")

if __name__ == "__main__":
    main()
