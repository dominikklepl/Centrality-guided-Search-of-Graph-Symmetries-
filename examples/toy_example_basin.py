"""
A toy example demonstrating the BASIN algorithm for finding graph symmetries.

This example creates a simple graph with known symmetry structure using the
Lateral Random Model (LRM) and applies the BASIN algorithm to find symmetries.
"""

import os
import sys
import time
import numpy as np
import networkx as nx

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.data.graph_sampling import sample_lateral_random_model  # noqa: E402
from src.basin.opt import BASIN, multi_restart  # noqa: E402
from src.utils.visualization import visualize_symmetry, permutation_matrix_to_vector  # noqa: E402

def main():
    """Run the BASIN algorithm on a test graph."""
    # Create a random graph for testing
    print("Creating test graph...")
    graph = sample_lateral_random_model(
        num_nodes=20,
        base_density=0.15,
        symmetry_density=0.15,
        seed=42
    )
    
    # Convert to adjacency matrix
    A = nx.to_numpy_array(graph)
    
    print(f"Running BASIN on a graph with {A.shape[0]} nodes...")
    
    # Run BASIN algorithm
    start = time.time()
    opt = BASIN(
        A=np.zeros((10, 10)), 
        m=400,
        gamma=0.016,
        learning_rate=0.007,
        fixed_point_penalty_weight=600,
        beta=30,
        max_iter=30000,
        early_stopping_patience=100,
        eval_mode="hungarian",
        lambda_l2=0.0,
        lambda_ortho=0.0,
        verbose=True,
        use_GPU=True
    )
    opt.reset(A)
    
    P, S_value, all_runs = multi_restart(
        optimizer=opt,
        num_restarts=3,
        verbose=True,
    )
    end = time.time()
    
    print(f"Symmetry of the graph: {S_value:.4f}")
    print(f"Fixed points: {np.sum(np.diag(P))}")
    print(f"Time taken: {end - start:.4f} seconds")
    
    # Verify the resulting P matrix is valid
    is_valid = True
    # Check if P is a square matrix
    n = P.shape[0]
    if P.shape != (n, n):
        is_valid = False
    # Check if all entries are 0 or 1
    if not np.all(np.logical_or(P == 0, P == 1)):
        is_valid = False
    # Check if each row sums to 1
    if not np.all(np.sum(P, axis=1) == 1):
        is_valid = False
    # Check if each column sums to 1
    if not np.all(np.sum(P, axis=0) == 1):
        is_valid = False
        
    print(f"P is a valid permutation matrix: {is_valid}")
    
    # Convert to permutation vector for visualization
    perm_vector = permutation_matrix_to_vector(P)
    
    # Visualize the symmetry
    print("Visualizing the symmetry...")
    visualize_symmetry(A, perm_vector, f"BASIN (Score: {S_value:.6f})")

if __name__ == "__main__":
    main()
