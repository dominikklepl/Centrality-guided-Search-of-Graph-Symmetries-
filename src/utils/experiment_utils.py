"""Utility functions for running graph symmetry experiments."""

import os
import pickle
import csv
import numpy as np

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def get_all_test_files(specific_type=None):
    """Get all pickle files from the test directory.
    
    Args:
        specific_type: str, optional, specific graph type to filter by (e.g., 'BA', 'ER', 'LRM_ER_rewired')
        
    Returns:
        Dict mapping graph types to lists of file paths
    """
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

def is_already_processed(graph_file, graph_idx, graph_type, algorithm="random"):
    """Check if a graph has already been processed.
    
    Args:
        graph_file: str, path to the graph file
        graph_idx: int, index of the graph in the file
        graph_type: str, type of the graph (e.g., 'BA', 'ER', 'LRM_ER_rewired')
        algorithm: str, algorithm used for processing (default: "random")
        
    Returns:
        bool: True if the graph has already been processed
    """
    file_basename = os.path.basename(graph_file)
    
    # Extract filename info
    parts = file_basename.split('_')
    nodes_part = next(p for p in parts if p.startswith('nNodes'))
    density_part = next(p for p in parts if p.startswith('density'))
    
    if graph_type == 'LRM_ER_rewired':
        # Extract rewiring parameter for LRM graphs
        rew_part = next(p for p in parts if p.startswith('rew'))
        # Remove .p extension from rew_part if present
        rew_part = rew_part.rstrip('.p')
        base_name = f"{algorithm}_permutations_LRM_ER_{nodes_part}_{density_part}_{rew_part}_sim{graph_idx}"
    else:
        # For non-LRM graphs
        density_part = density_part.rstrip('.p')  # Remove .p extension if present
        base_name = f"{algorithm}_permutations_{graph_type}_{nodes_part}_{density_part}_sim{graph_idx}"
    
    csv_file = os.path.join('solutions', algorithm, graph_type, 'Permutations', f"{base_name}.csv")
    return os.path.exists(csv_file)

def collect_results_for_file(file_results, algorithm="random"):
    """Collect results for all indices of the same file.
    
    Args:
        file_results: list of dictionaries with results
        algorithm: str, algorithm used for processing (default: "random")
    """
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
    
    # Create timing filename by extracting parts - strip any existing .p extension first
    timing_base_name = base_name.rstrip('.p').replace(f"{algorithm}_", f"{algorithm}_time_")
    timing_file = os.path.join('solutions', algorithm, graph_type, f"{timing_base_name}.csv")
    with open(timing_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Graph_Index', 'Total_Time', 'Solution_Time', 'Time_Per_Iteration', 'Value', 'Iterations', 'Fixed_Points'])
        for result in file_results:
            writer.writerow([
                result['index'],
                result['total_time'],
                result['time'],
                result['time'] / result['n_iter'],
                result['value'],
                result['n_iter'],
                result.get('fixed_points', 0)  # Use get() to handle older results without fixed_points
            ])
    
    print(f"  Saved timing information to {timing_file}")
    
    # Fill in the permutations
    for i, result in enumerate(file_results):
        perm_matrix = np.zeros((perm_length, perm_length))
        for j, p in enumerate(result['permutation']):
            perm_matrix[j, int(p)] = 1
        all_permutations[i] = perm_matrix
    
    # Save to pickle without double .p extension
    clean_base_name = base_name.rstrip('.p')
    output_file = os.path.join('solutions', algorithm, graph_type, f"{clean_base_name}.p")
    with open(output_file, 'wb') as f:
        pickle.dump(all_permutations, f)
    
    print(f"  Saved combined results to {output_file}")
    print(f"  Permutation array shape: {all_permutations.shape}")

def get_permutation_output_paths(graph_file, graph_idx, graph_type, algorithm="random", create_dirs=True):
    """Get output paths for saving permutation results.
    
    Args:
        graph_file: str, path to the graph file
        graph_idx: int, index of the graph in the file
        graph_type: str, type of the graph
        algorithm: str, algorithm used for processing (default: "random")
        create_dirs: bool, whether to create output directories (default: True)
        
    Returns:
        tuple: (output_dir, permutations_dir, base_name)
    """
    # Extract info from filename
    file_basename = os.path.basename(graph_file)
    
    # Prepare output directories
    output_dir = os.path.join('solutions', algorithm, graph_type)
    permutations_dir = os.path.join(output_dir, 'Permutations')
    
    if create_dirs:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(permutations_dir, exist_ok=True)
    
    # Extract filename info for naming results
    parts = file_basename.split('_')
    nodes_part = next(p for p in parts if p.startswith('nNodes'))
    density_part = next(p for p in parts if p.startswith('density'))
    
    if graph_type == 'LRM_ER_rewired':
        # Extract rewiring parameter for LRM graphs
        rew_part = next(p for p in parts if p.startswith('rew'))
        # Remove .p extension from rew_part if present
        rew_part = rew_part.rstrip('.p')
        base_name = f"{algorithm}_permutations_LRM_ER_{nodes_part}_{density_part}_{rew_part}_sim{graph_idx}"
        pickle_base_name = f"{algorithm}_LRM_ER_{nodes_part}_{density_part}_{rew_part}"
    else:
        # For non-LRM graphs
        density_part = density_part.rstrip('.p')  # Remove .p extension if present
        base_name = f"{algorithm}_permutations_{graph_type}_{nodes_part}_{density_part}_sim{graph_idx}"
        pickle_base_name = f"{algorithm}_{graph_type}_{nodes_part}_{density_part}"
    
    return output_dir, permutations_dir, base_name, pickle_base_name

def save_permutation_result(permutation, graph_file, graph_idx, graph_type, algorithm="random"):
    """Save a permutation result to CSV.
    
    Args:
        permutation: numpy array, the permutation to save
        graph_file: str, path to the graph file
        graph_idx: int, index of the graph in the file
        graph_type: str, type of the graph
        algorithm: str, algorithm used for processing (default: "random")
        
    Returns:
        str: path to the saved CSV file
    """
    _, permutations_dir, base_name, _ = get_permutation_output_paths(
        graph_file, graph_idx, graph_type, algorithm
    )
    
    # Remove any ".p" extension from the base_name to avoid filenames like "name.p.csv"
    clean_base_name = base_name.rstrip('.p')
    csv_file = os.path.join(permutations_dir, f"{clean_base_name}.csv")
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(permutation)
    
    return csv_file
