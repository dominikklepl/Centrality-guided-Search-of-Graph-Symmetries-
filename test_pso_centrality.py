#!/usr/bin/env python3
"""
Test script for the centrality-guided PSO implementation.
This compares the performance of standard PSO vs. centrality-guided PSO
on a simple test graph.
"""

import os
import sys
import numpy as np
import time
import networkx as nx
import matplotlib.pyplot as plt

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

# Import PSO algorithms
from src.pso.pso import optimize_multiple_runs as optimize_std_pso
from src.pso.pso_centrality import optimize_multiple_runs as optimize_centrality_pso

def create_test_graph(n=20, p=0.3, seed=42):
    """Create a random Erdős-Rényi graph for testing."""
    np.random.seed(seed)
    # Create a random graph
    G = nx.erdos_renyi_graph(n, p, seed=seed)
    # Get adjacency matrix
    A = nx.to_numpy_array(G)
    return A, G

def print_result_stats(name, perm, score, fixed_points, time_taken):
    """Print statistics about the optimization result."""
    print(f"\n{name} Results:")
    print(f"  Final score: {score:.6f}")
    print(f"  Fixed points: {fixed_points}")
    print(f"  Time taken: {time_taken:.3f} seconds")
    print(f"  First 10 mappings: {perm[:10]}")

def main():
    """Test and compare standard PSO vs. centrality-guided PSO."""
    print("Creating test graph...")
    A, G = create_test_graph(n=30, p=0.3, seed=42)
    n = A.shape[0]
    
    # Compute and print centrality measures for reference
    print("\nComputing eigenvector centrality...")
    centrality = nx.eigenvector_centrality_numpy(G)
    print("Node centralities (first 5 nodes):")
    for i in range(5):
        print(f"  Node {i}: {centrality[i]:.4f}")
    
    # Common PSO parameters
    pso_params = {
        'n_particles': 20,
        'inertia_weight': 0.7,
        'cognitive_weight': 1.5,
        'social_weight': 1.5,
        'fixed_point_penalty': 10.0,
        'max_iter': 100,
        'patience': 20,
        'verbose': True
    }
    
    # Test standard PSO
    print("\nRunning standard PSO...")
    start_time = time.time()
    perm_std, score_std, fp_std = optimize_std_pso(
        A, 
        n_runs=2,
        seed=42,
        **pso_params
    )
    std_time = time.time() - start_time
    
    # Convert permutation matrix to list
    perm_list_std = np.where(perm_std == 1)[1]
    
    # Test centrality-guided PSO
    print("\nRunning centrality-guided PSO...")
    # Add centrality-specific parameters
    centrality_params = pso_params.copy()
    centrality_params.update({
        'centrality_weight': 0.5,
        'centrality_division_constant': 1.0
    })
    
    start_time = time.time()
    perm_cent, score_cent, fp_cent = optimize_centrality_pso(
        A, 
        n_runs=2,
        seed=42,
        **centrality_params
    )
    cent_time = time.time() - start_time
    
    # Convert permutation matrix to list
    perm_list_cent = np.where(perm_cent == 1)[1]
    
    # Print results
    print_result_stats("Standard PSO", perm_list_std, score_std, fp_std, std_time)
    print_result_stats("Centrality-guided PSO", perm_list_cent, score_cent, fp_cent, cent_time)
    
    # Compare results
    print("\nComparison:")
    if score_cent < score_std:
        improvement = (score_std - score_cent) / score_std * 100
        print(f"  Centrality-guided PSO improved the score by {improvement:.2f}%")
    elif score_std < score_cent:
        degradation = (score_cent - score_std) / score_std * 100
        print(f"  Standard PSO performed better by {degradation:.2f}%")
    else:
        print("  Both methods achieved the same score")
    
    # Compare speed
    speed_diff = (std_time - cent_time) / std_time * 100
    if speed_diff > 0:
        print(f"  Centrality-guided PSO was {speed_diff:.2f}% faster")
    else:
        print(f"  Standard PSO was {-speed_diff:.2f}% faster")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
