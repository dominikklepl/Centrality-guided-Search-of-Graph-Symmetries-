#!/usr/bin/env python3

import os
import sys
import pickle
import numpy as np
import csv
import time
import argparse
import multiprocessing
import traceback

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

def random_permutation_search(A, n_iter, rng):
    """Search for a permutation that minimizes the graph's symmetry value.
    
    Args:
        A: numpy array, adjacency matrix of the graph
        n_iter: int, number of random permutations to try
        rng: numpy.random.Generator, random number generator
        
    Returns:
        best_perm: numpy array, best permutation found
        best_value: float, best symmetry value found
        time_taken: float, time taken to find the solution
    """
    N = A.shape[0]
    best_value = float('inf')
    best_perm = None
    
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
        
        if value < best_value:
            best_value = value
            best_perm = perm.copy()
    
    time_taken = time.time() - start_time
    return best_perm, best_value, time_taken

def get_all_test_files(specific_type=None):
    """Get all pickle files from the test directory."""
    test_dir = os.path.join(PROJECT_ROOT, 'data/test')
    
    subdirs = [d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))]
    if specific_type:
        if specific_type in subdirs:
            subdirs = [specific_type]
        else:
            print(f"Warning: Graph type '{specific_type}' not found in test directory")
            return {}
    
    all_files = {}
    for subdir in subdirs:
        all_files[subdir] = []
        subdir_path = os.path.join(test_dir, subdir)
        
        pickles = [f for f in os.listdir(subdir_path) 
                  if f.endswith('.p') and not f.endswith('_allInfo.p')]
        
        for pickle_file in pickles:
            all_files[subdir].append(os.path.join(subdir_path, pickle_file))
    
    return all_files

def is_already_processed(graph_file, graph_idx, graph_type):
    """Check if a graph has already been processed."""
    file_basename = os.path.basename(graph_file)
    
    # Extract filename info
    if graph_type == 'LRM_ER_rewired':
        parts = file_basename.split('_')
        nodes_part = next(p for p in parts if p.startswith('nNodes'))
        density_part = next(p for p in parts if p.startswith('density'))
        base_name = f"random_permutations_LRM_ER_{nodes_part}_{density_part}_sim{graph_idx}"
    else:
        parts = file_basename.split('_')
        nodes_part = next(p for p in parts if p.startswith('nNodes'))
        density_part = next(p for p in parts if p.startswith('density'))
        base_name = f"random_permutations_{graph_type}_{nodes_part}_{density_part}_sim{graph_idx}"
    
    csv_file = os.path.join('solutions', 'random', graph_type, 'Permutations', f"{base_name}.csv")
    return os.path.exists(csv_file)

def process_graph(graph_file, graph_idx, n_iter, seed=42):
    """Process a single graph using random search."""
    print(f"Processing {graph_file}, graph index {graph_idx}")
    
    try:
        # Load graph
        with open(graph_file, 'rb') as f:
            graphs = pickle.load(f)
            A = graphs[graph_idx]
        
        # Extract info from filename
        file_basename = os.path.basename(graph_file)
        graph_type = os.path.basename(os.path.dirname(graph_file))
        
        # Prepare output directories
        output_dir = os.path.join('solutions', 'random', graph_type)
        permutations_dir = os.path.join(output_dir, 'Permutations')
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(permutations_dir, exist_ok=True)
        
        # Run random search
        rng = np.random.default_rng(seed)
        total_start_time = time.time()
        permutation, value, solution_time = random_permutation_search(A, n_iter, rng)
        total_time = time.time() - total_start_time
        
        print(f"  Solution found for graph {graph_idx} in {solution_time:.2f}s (value: {value:.4f})")
        
        # Extract filename info for naming results
        parts = file_basename.split('_')
        nodes_part = next(p for p in parts if p.startswith('nNodes'))
        density_part = next(p for p in parts if p.startswith('density'))
        if graph_type == 'LRM_ER_rewired':
            base_name = f"random_permutations_LRM_ER_{nodes_part}_{density_part}_sim{graph_idx}"
            pickle_base_name = f"random_LRM_ER_{nodes_part}_{density_part}.p"
        else:
            base_name = f"random_permutations_{graph_type}_{nodes_part}_{density_part}_sim{graph_idx}"
            pickle_base_name = f"random_{graph_type}_{nodes_part}_{density_part}.p"
        
        # Save the permutation to CSV
        csv_file = os.path.join(permutations_dir, f"{base_name}.csv")
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(permutation)
        
        print(f"  Saved permutation to {csv_file}")
        
        return {
            'file': graph_file,
            'index': graph_idx,
            'permutation': permutation,
            'time': solution_time,
            'total_time': total_time,
            'value': value,
            'graph_type': graph_type,
            'base_name': pickle_base_name,
            'n_iter': n_iter
        }
    
    except Exception as e:
        print(f"Error processing {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None

def collect_results_for_file(file_results):
    """Collect results for all indices of the same file."""
    if not file_results:
        return
    
    file_results.sort(key=lambda x: x['index'])
    
    graph_type = file_results[0]['graph_type']
    base_name = file_results[0]['base_name']
    file_path = file_results[0]['file']
    
    print(f"\nCollecting results for {file_path}")
    print(f"  Base name: {base_name}")
    print(f"  Number of graphs: {len(file_results)}")
    
    # Create a 3D array of permutations
    perm_length = len(file_results[0]['permutation'])
    num_graphs = len(file_results)
    all_permutations = np.zeros((num_graphs, perm_length, perm_length))
    
    # Create timing filename by extracting parts
    timing_base_name = base_name.replace('random_', 'random_time_').replace('.p', '')
    timing_file = os.path.join('solutions', 'random', graph_type, f"{timing_base_name}.csv")
    with open(timing_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Graph_Index', 'Total_Time', 'Solution_Time', 'Time_Per_Iteration', 'Value', 'Iterations'])
        for result in file_results:
            writer.writerow([
                result['index'],
                result['total_time'],
                result['time'],
                result['time'] / result['n_iter'],
                result['value'],
                result['n_iter']
            ])
    
    print(f"  Saved timing information to {timing_file}")
    
    # Fill in the permutations
    for i, result in enumerate(file_results):
        perm_matrix = np.zeros((perm_length, perm_length))
        for j, p in enumerate(result['permutation']):
            perm_matrix[j, int(p)] = 1
        all_permutations[i] = perm_matrix
    
    # Save to pickle without double .p extension
    output_file = os.path.join('solutions', 'random', graph_type, f"{base_name}")
    with open(output_file, 'wb') as f:
        pickle.dump(all_permutations, f)
    
    print(f"  Saved combined results to {output_file}")
    print(f"  Permutation array shape: {all_permutations.shape}")

def main():
    """Process all test graphs with random search."""
    parser = argparse.ArgumentParser(description="Run random permutation search on test graphs")
    parser.add_argument("--n-iter", type=int, required=True, help="Number of random permutations to try")
    parser.add_argument("--graph-type", type=str, help="Only process specific graph type (BA, ER, LRM_ER_rewired)")
    parser.add_argument("--file", type=str, help="Only process specific file (full path)")
    parser.add_argument("--index", type=int, help="Only process specific graph index")
    parser.add_argument("--no-parallel", action="store_true", help="Disable parallel processing")
    args = parser.parse_args()
    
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
                    if is_already_processed(file, graph_idx, graph_type):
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
            process_args = [(file, idx, args.n_iter, 42 + idx) for file, idx in all_tasks]
            for result in pool.starmap(process_graph, process_args):
                if result:
                    results.append(result)
                    if result['file'] not in file_results:
                        file_results[result['file']] = []
                    file_results[result['file']].append(result)
    else:
        for file, idx in all_tasks:
            result = process_graph(file, idx, args.n_iter, 42 + idx)
            if result:
                results.append(result)
                if result['file'] not in file_results:
                    file_results[result['file']] = []
                file_results[result['file']].append(result)
    
    # Collect and save results
    print("\nCollecting results by file...")
    for file, file_result_list in file_results.items():
        if file_result_list:
            collect_results_for_file(file_result_list)
    
    print(f"Processed {len(results)} graphs in total.")
    print("Done!")

if __name__ == "__main__":
    main()
