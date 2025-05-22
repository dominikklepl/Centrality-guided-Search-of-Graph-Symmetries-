#!/usr/bin/env python3
# filepath: /home/dominikklepl/Documents/Work/Finding Graph Symmetries/run_ga_on_all_graphs.py

import os
import sys
import pickle
import numpy as np
import csv
import time
import argparse
import multiprocessing
import traceback

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'src/genetic_algorithm'))

from genetic_algorithm.run_GA import islands

# Dictionary to keep track of tasks for each file
file_to_tasks = {}

def get_all_test_files(specific_type=None):
    """Get all pickle files from the test directory.
    
    Args:
        specific_type: Optional string to filter only specific graph types (BA, ER, LRM_ER_rewired)
    """
    test_dir = os.path.join(os.path.dirname(__file__), 'data/test')
    
    # Get all subdirectories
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
        
        # Get all pickle files that don't end with _allInfo.p
        pickles = [f for f in os.listdir(subdir_path) if f.endswith('.p') and not f.endswith('_allInfo.p')]
        
        for pickle_file in pickles:
            all_files[subdir].append(os.path.join(subdir_path, pickle_file))
    
    return all_files

def is_already_processed(graph_file, graph_idx, graph_type):
    """Check if a graph has already been processed by looking for its CSV file."""
    file_basename = os.path.basename(graph_file)
    
    # Extract filename info
    if graph_type == 'LRM_ER_rewired':
        parts = file_basename.split('_')
        nodes_part = next(p for p in parts if p.startswith('nNodes'))
        density_part = next(p for p in parts if p.startswith('density'))
        base_name = f"GA_permutations_LRM_ER_{nodes_part}_{density_part}_sim{graph_idx}"
    else:
        parts = file_basename.split('_')
        nodes_part = next(p for p in parts if p.startswith('nNodes'))
        density_part = next(p for p in parts if p.startswith('density'))
        base_name = f"GA_permutations_{graph_type}_{nodes_part}_{density_part}_sim{graph_idx}"
    
    csv_file = os.path.join('solutions', 'GA', graph_type, 'Permutations', f"{base_name}.csv")
    return os.path.exists(csv_file)

def process_graph(graph_file, graph_idx, seed=42):
    """Process a single graph from a file at given index."""
    print(f"Processing {graph_file}, graph index {graph_idx}")
    
    try:
        # Extract info from filename
        file_basename = os.path.basename(graph_file)
        graph_type = os.path.basename(os.path.dirname(graph_file))  # BA, ER, or LRM_ER_rewired
        
        # Prepare output directories
        output_dir = os.path.join('solutions', 'GA', graph_type)
        permutations_dir = os.path.join(output_dir, 'Permutations')
        
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(permutations_dir, exist_ok=True)
        
        # Run the genetic algorithm
        start_time = time.time()
        solution_time, permutation = islands(graph_file, graph_idx, np.random.default_rng(seed))
        total_time = time.time() - start_time
        
        print(f"  Solution found for graph {graph_idx} in {solution_time:.2f}s")
        
        # Extract filename info for naming results
        if graph_type == 'LRM_ER_rewired':
            # Handle LRM files which have a more complex naming pattern
            parts = file_basename.split('_')
            nodes_part = next(p for p in parts if p.startswith('nNodes'))
            density_part = next(p for p in parts if p.startswith('density'))
            base_name = f"GA_permutations_LRM_ER_{nodes_part}_{density_part}_sim{graph_idx}"
            pickle_base_name = f"GA_LRM_ER_{nodes_part}_{density_part}"
        else:
            # Handle ER and BA files
            parts = file_basename.split('_')
            nodes_part = next(p for p in parts if p.startswith('nNodes'))
            density_part = next(p for p in parts if p.startswith('density'))
            base_name = f"GA_permutations_{graph_type}_{nodes_part}_{density_part}_sim{graph_idx}"
            pickle_base_name = f"GA_{graph_type}_{nodes_part}_{density_part}"
        
        # Save the permutation to CSV
        csv_file = os.path.join(permutations_dir, f"{base_name}.csv")
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            # Write permutation as a single row with comma-separated values
            writer.writerow(permutation)
        
        print(f"  Saved permutation to {csv_file}")
        
        # Return info needed to later update the main pickle file
        return {
            'file': graph_file,
            'index': graph_idx,
            'permutation': permutation,
            'time': total_time,
            'graph_type': graph_type,
            'base_name': pickle_base_name
        }
    
    except Exception as e:
        print(f"Error processing {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None

def collect_results_for_file(file_results):
    """Collect results for all indices of the same file and create the main pickle."""
    if not file_results:
        return
    
    # Sort results by index to ensure we maintain the original order
    file_results.sort(key=lambda x: x['index'])
    
    graph_type = file_results[0]['graph_type']
    base_name = file_results[0]['base_name']
    file_path = file_results[0]['file']
    
    print(f"\nCollecting results for {file_path}")
    print(f"  Base name: {base_name}")
    print(f"  Number of graphs: {len(file_results)}")
    
    # Create a 3D array of permutations
    # First, get the length of a permutation (should be the same for all)
    perm_length = len(file_results[0]['permutation'])
    
    # Create the array for all permutations (1 per original graph)
    num_graphs = len(file_results)
    all_permutations = np.zeros((num_graphs, perm_length, perm_length))
    
    # Fill in the permutations
    for i, result in enumerate(file_results):
        # Create permutation matrix (rows and columns)
        perm_matrix = np.zeros((perm_length, perm_length))
        
        # Set 1s at positions indicated by the permutation
        for j, p in enumerate(result['permutation']):
            perm_matrix[j, int(p)] = 1
            
        all_permutations[i] = perm_matrix
    
    # Save to pickle
    output_file = os.path.join('solutions', 'GA', graph_type, f"{base_name}.p")
    with open(output_file, 'wb') as f:
        pickle.dump(all_permutations, f)
    
    print(f"  Saved combined results to {output_file}")
    print(f"  Permutation array shape: {all_permutations.shape}")

def main():
    """Process all test graphs in parallel."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Run genetic algorithm on all test graphs")
    parser.add_argument("--graph-type", type=str, help="Only process specific graph type (BA, ER, LRM_ER_rewired)")
    parser.add_argument("--file", type=str, help="Only process specific file (full path)")
    parser.add_argument("--index", type=int, help="Only process specific graph index")
    parser.add_argument("--no-parallel", action="store_true", help="Disable parallel processing")
    args = parser.parse_args()
    
    # Get test files based on arguments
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
        num_cpus = max(1, multiprocessing.cpu_count() - 1)  # Leave one CPU free
        print(f"Using {num_cpus} CPU cores for parallel processing")
    else:
        print("Running in single-process mode (no parallelism)")
    
    # Store all tasks to run
    all_tasks = []
    
    # Organize by file first to process files one at a time
    for graph_type, files in all_files.items():
        print(f"Scheduling {graph_type} graphs...")
        
        for file in files:
            # Load the file to see how many graphs it contains
            try:
                with open(file, 'rb') as f:
                    data = pickle.load(f)
                
                num_graphs = len(data)
                print(f"  {file}: {num_graphs} graphs")
                
                # Store file-specific tasks
                file_tasks = []
                
                for graph_idx in range(num_graphs):
                    # Skip if not the requested index
                    if args.index is not None and graph_idx != args.index:
                        continue
                    
                    # Skip if already processed
                    if is_already_processed(file, graph_idx, graph_type):
                        print(f"  Skipping already processed graph {graph_idx} in {file}")
                        continue
                        
                    # Add this graph to the processing queue
                    task = (file, graph_idx)
                    all_tasks.append(task)
                    file_tasks.append(task)
                
                # Store the file and its tasks for later collection
                # We'll use this when we need to collect all permutations for a file
                file_to_tasks[file] = file_tasks
                
            except Exception as e:
                print(f"  Error loading {file}: {e}")
                traceback.print_exc()
    
    print(f"Scheduled {len(all_tasks)} total graph processing tasks")
    
    # Exit if no tasks to run
    if not all_tasks:
        print("No tasks to run. Exiting.")
        return
    
    # Process all graphs
    results = []
    file_results = {}
    
    if use_parallel and len(all_tasks) > 1:
        # Parallel processing
        with multiprocessing.Pool(processes=num_cpus) as pool:
            # Create a list of arguments for each process_graph call
            process_args = [(file, idx, 42 + idx) for file, idx in all_tasks]
            
            # Map the process_graph function to all tasks
            for result in pool.starmap(process_graph, process_args):
                if result:
                    results.append(result)
                    
                    # Add to file-specific results
                    if result['file'] not in file_results:
                        file_results[result['file']] = []
                    file_results[result['file']].append(result)
    else:
        # Sequential processing
        for file, idx in all_tasks:
            result = process_graph(file, idx, 42 + idx)
            if result:
                results.append(result)
                
                # Add to file-specific results
                if result['file'] not in file_results:
                    file_results[result['file']] = []
                file_results[result['file']].append(result)
    
    # Collect results for each file
    print("\nCollecting results by file...")
    for file, file_result_list in file_results.items():
        if file_result_list:
            collect_results_for_file(file_result_list)
    
    print(f"Processed {len(results)} graphs in total.")
    print("Done!")

# Dictionary to keep track of tasks for each file
file_to_tasks = {}

if __name__ == "__main__":
    main()
