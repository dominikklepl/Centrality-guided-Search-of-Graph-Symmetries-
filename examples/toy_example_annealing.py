"""
A toy example demonstrating the Simulated Annealing algorithm for finding graph symmetries.

This example creates a simple graph with known symmetry structure using the
Lateral Random Model (LRM) and applies Simulated Annealing to find symmetries.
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
from src.annealing.sa_eigenvector_two_step import annealing  # noqa: E402
from src.utils.visualization import visualize_symmetry  # noqa: E402

def main():
    """Run the Simulated Annealing algorithm on a test graph."""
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
    
    print(f"Running Simulated Annealing on a graph with {A.shape[0]} nodes...")
    
    # Run Simulated Annealing algorithm
    start = time.time()
    
    # The annealing function returns a permutation vector and the symmetry score
    permutation, symmetry_score = annealing(
        A, 
        steps=5000  # Number of annealing steps
    )
    
    end = time.time()
    
    # Calculate the number of fixed points
    fixed_points = sum(i == p for i, p in enumerate(permutation))
    
    print(f"Symmetry of the graph: {symmetry_score:.4f}")
    print(f"Fixed points: {fixed_points}")
    print(f"Time taken: {end - start:.4f} seconds")
    
    # Convert permutation vector to matrix for visualization
    n = A.shape[0]
    P = np.zeros((n, n))
    P[np.arange(n), permutation] = 1
    
    # Recalculate symmetry score using Frobenius norm
    PAP = P @ A @ P.T
    frobenius_score = np.linalg.norm(A - PAP, ord="fro") ** 2 / (n * (n - 1))
    
    print(f"Recalculated symmetry score: {frobenius_score:.4f}")
    
    # Visualize the symmetry
    print("Visualizing the symmetry...")
    visualize_symmetry(A, permutation, f"Simulated Annealing (Score: {symmetry_score:.6f})")

if __name__ == "__main__":
    main()
