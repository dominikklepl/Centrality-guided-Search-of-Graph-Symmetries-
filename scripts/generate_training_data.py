#!/usr/bin/env python3
# filepath: /home/dominikklepl/Documents/Work/Finding Graph Symmetries/src/generate_training_data.py

import os
import pickle
import networkx as nx
import sys

# Ensure src is importable regardless of script location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.data.graph_sampling import (  # noqa: E402
    sample_erdos_renyi,
    sample_barabasi_albert,
    sample_lateral_random_model,
    sample_rewired_lateral_random_model
)

def save_graph_samples(graphs, output_path):
    """
    Saves a dictionary of graph adjacency matrices to a pickle file.
    
    Parameters:
    graphs: dict
        Dictionary with integer keys and adjacency matrices as values.
    output_path: str
        Path where the pickle file will be saved.
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save the dictionary of graphs
    with open(output_path, 'wb') as f:
        pickle.dump(graphs, f)
    
    print(f"Saved {len(graphs)} graph samples to {output_path}")

def adjacency_matrix(graph):
    """
    Converts a networkx graph to its adjacency matrix.
    
    Parameters:
    graph: networkx.Graph
        The graph to convert.
        
    Returns:
    numpy.ndarray
        The adjacency matrix of the graph.
    """
    return nx.to_numpy_array(graph)

def generate_er_graphs(num_samples, num_nodes_list, density_list, seed=None):
    """
    Generates Erdos-Renyi graph samples with different node counts and densities.
    
    Parameters:
    num_samples: int
        Number of samples to generate for each configuration.
    num_nodes_list: list
        List of node counts to use.
    density_list: list
        List of edge densities to use (values between 0 and 1).
    seed: int, optional
        Seed for random number generator.
        
    Returns:
    dict
        Dictionary with tuples (nodes, density) as keys and dictionaries of graph samples as values.
    """
    results = {}
    
    for num_nodes in num_nodes_list:
        for density in density_list:
            graph_dict = {}
            
            for i in range(num_samples):
                # Use a different seed for each sample
                sample_seed = None if seed is None else seed + i
                graph = sample_erdos_renyi(num_nodes, density, seed=sample_seed)
                graph_dict[i] = adjacency_matrix(graph)
            
            # Store with key (num_nodes, density)
            results[(num_nodes, density)] = graph_dict
    
    return results

def generate_ba_graphs(num_samples, num_nodes_list, density_list, seed=None):
    """
    Generates Barabasi-Albert graph samples with different node counts and densities.
    
    Parameters:
    num_samples: int
        Number of samples to generate for each configuration.
    num_nodes_list: list
        List of node counts to use.
    density_list: list
        List of edge densities to use (values between 0 and 1).
    seed: int, optional
        Seed for random number generator.
        
    Returns:
    dict
        Dictionary with tuples (nodes, density) as keys and dictionaries of graph samples as values.
    """
    results = {}
    
    for num_nodes in num_nodes_list:
        for density in density_list:
            graph_dict = {}
            
            for i in range(num_samples):
                # Use a different seed for each sample
                sample_seed = None if seed is None else seed + i
                graph = sample_barabasi_albert(num_nodes, density, seed=sample_seed)
                graph_dict[i] = adjacency_matrix(graph)
            
            # Store with key (num_nodes, density)
            results[(num_nodes, density)] = graph_dict
    
    return results

def generate_lrm_er_rewired_graphs(num_samples, num_nodes_list, density_list, rewiring_list, seed=None):
    """
    Generates rewired Lateral Random Model graphs with ER base and different configurations.
    
    Parameters:
    num_samples: int
        Number of samples to generate for each configuration.
    num_nodes_list: list
        List of node counts to use (must be even numbers).
    density_list: list
        List of edge densities to use (values between 0 and 1).
    rewiring_list: list
        List of rewiring counts to use.
    seed: int, optional
        Seed for random number generator.
        
    Returns:
    dict
        Dictionary with tuples (nodes, density, rewiring) as keys and dictionaries of graph samples as values.
    """
    results = {}
    
    for num_nodes in num_nodes_list:
        if num_nodes % 2 != 0:
            print(f"Warning: Skipping {num_nodes} nodes for LRM as it's not even.")
            continue
            
        for density in density_list:
            for rewiring in rewiring_list:
                graph_dict = {}
                
                for i in range(num_samples):
                    # Use a different seed for each sample
                    sample_seed = None if seed is None else seed + i
                    
                    if rewiring == 0:
                        # For rewiring=0, use the standard LRM
                        graph = sample_lateral_random_model(
                            num_nodes, density, 0.15, base_type="ER", seed=sample_seed
                        )
                    else:
                        # For rewiring>0, use the rewired LRM
                        rewiring_k = int(rewiring/100 * num_nodes)
                        graph = sample_rewired_lateral_random_model(
                            num_nodes, density, 0.15, rewiring_k, base_type="ER", seed=sample_seed
                        )
                    
                    graph_dict[i] = adjacency_matrix(graph)
                
                # Store with key (num_nodes, density, rewiring)
                results[(num_nodes, density, rewiring)] = graph_dict
    
    return results

def main():
    raise SystemExit(
        "scripts/generate_training_data.py is the V1 generator and is "
        "superseded by scripts/generate_graphs.py.\n\n"
        "It samples without the connectivity filter, without per-graph derived "
        "seeds and without a manifest, so running it would silently reintroduce "
        "the disconnected graphs V2 removes. Use:\n\n"
        "    python scripts/generate_graphs.py --split training --samples 3\n"
        "    python scripts/generate_graphs.py --split test --samples 100\n"
    )

    # Parameters
    num_samples = 3
    num_nodes_list = [20, 50, 100] 
    density_list = [0.15, 0.4] 
    lrm_num_nodes_list = [50, 100]  # For LRM graphs
    lrm_density_list = [0.15, 0.4]  # For LRM graphs
    rewiring_list = [0, 3]
    base_seed = 42  # For reproducibility
    
    #print how many grahs will be generated in total
    total_graphs = (
        len(num_nodes_list) * len(density_list) * num_samples +  # ER
        len(num_nodes_list) * len(density_list) * num_samples +  # BA
        len(lrm_num_nodes_list) * len(lrm_density_list) * len(rewiring_list) * num_samples  # LRM_ER_rewired
    )
    print(f"Generating a total of {total_graphs} graphs...")
    
    # Output directory
    output_dir = "data/training"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create subdirectories
    er_dir = os.path.join(output_dir, "ER")
    ba_dir = os.path.join(output_dir, "BA")
    lrm_er_rewired_dir = os.path.join(output_dir, "LRM_ER_rewired")
    
    os.makedirs(er_dir, exist_ok=True)
    os.makedirs(ba_dir, exist_ok=True)
    os.makedirs(lrm_er_rewired_dir, exist_ok=True)
    
    # Generate ER graphs
    print("Generating Erdos-Renyi (ER) graphs...")
    er_results = generate_er_graphs(num_samples, num_nodes_list, density_list, seed=base_seed)
    
    for (num_nodes, density), graph_dict in er_results.items():
        density_pct = int(density * 100)
        file_path = os.path.join(er_dir, f"ER_nNodes{num_nodes}_density{density_pct}.p")
        save_graph_samples(graph_dict, file_path)
    
    # Generate BA graphs
    print("\nGenerating Barabasi-Albert (BA) graphs...")
    ba_results = generate_ba_graphs(num_samples, num_nodes_list, density_list, seed=base_seed + 1000)
    
    for (num_nodes, density), graph_dict in ba_results.items():
        density_pct = int(density * 100)
        file_path = os.path.join(ba_dir, f"BA_nNodes{num_nodes}_density{density_pct}.p")
        save_graph_samples(graph_dict, file_path)
    
    # Generate LRM_ER_rewired graphs
    print("\nGenerating LRM_ER_rewired graphs...")
    lrm_results = generate_lrm_er_rewired_graphs(
        num_samples, lrm_num_nodes_list, lrm_density_list, rewiring_list, seed=base_seed + 2000
    )
    
    for (num_nodes, density, rewiring), graph_dict in lrm_results.items():
        density_pct = int(density * 100)
        
        # Save regular file
        regular_file_path = os.path.join(
            lrm_er_rewired_dir, f"LRM_ER_nNodes{num_nodes}_density{density_pct}_rew{rewiring}.p"
        )
        save_graph_samples(graph_dict, regular_file_path)
    
    print("\nAll training data generated successfully!")

if __name__ == "__main__":
    main()
