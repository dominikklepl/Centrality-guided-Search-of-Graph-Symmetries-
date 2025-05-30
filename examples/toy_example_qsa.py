"""
A toy example demonstrating the Quadratic Symmetry Approximator (QSA) algorithm for finding graph symmetries.

This example creates a simple graph with known symmetry structure using the
Lateral Random Model (LRM) and applies QSA to find symmetries.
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
from src.qsa.opt import QSA  # noqa: E402
from src.utils.visualization import visualize_symmetry  # noqa: E402


def main():
    """Run the Quadratic Symmetry Approximator algorithm on a test graph."""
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
    n = A.shape[0]
    
    print(f"Running Quadratic Symmetry Approximator on a graph with {n} nodes...")
    
    # Run QSA algorithm
    start = time.time()
    
    # Initialize the QSA solver
    qsa = QSA(
        max_iter=5000,  # Maximum number of Frank-Wolfe iterations
        tol=1e-8,       # Convergence tolerance
        rng=42,         # Random seed for reproducibility
        verbose=1       # Show progress bar
    )
    
    # Set the penalty parameter c for fixed points
    # Higher values encourage more fixed points
    c = 10.0  # Penalty value for diagonal elements
    
    # Solve the approximate symmetry problem
    result = qsa.solve(
        A=A, 
        c=c,
        P0="random_doubly_stochastic"  # Initialization method
    )
    
    # Extract the doubly stochastic matrix P
    P_ds = result["P"]
    
    # Convert to a permutation matrix using the Hungarian algorithm
    from scipy.optimize import linear_sum_assignment
    row_ind, col_ind = linear_sum_assignment(-P_ds)  # Negative for maximization
    
    # Create permutation matrix
    P = np.zeros((n, n))
    P[row_ind, col_ind] = 1
    
    # Convert permutation matrix to permutation vector
    permutation = col_ind  # The column indices give the permutation
    
    end = time.time()
    
    # Calculate symmetry score using Frobenius norm
    PAP = P @ A @ P.T
    symmetry_score = np.linalg.norm(A - PAP, ord="fro") ** 2 / (n * (n - 1))
    
    # Calculate the number of fixed points
    fixed_points = sum(i == p for i, p in enumerate(permutation))
    
    print(f"Symmetry of the graph: {symmetry_score:.6f}")
    print(f"Fixed points: {fixed_points}")
    print(f"Time taken: {end - start:.4f} seconds")
    
    # Print a few rows of the doubly stochastic matrix to show what it looks like
    print("\nSample rows from doubly stochastic matrix (P_ds):")
    print(P_ds[:5, :5])  # Show top-left 5x5 submatrix
    
    # Show before and after adjacency matrices for visual comparison
    print("\nVisualizing the symmetry effect on the adjacency matrix:")
    print("Original A[:5, :5]:")
    print(A[:5, :5])
    print("\nTransformed PAP[:5, :5]:")
    print(PAP[:5, :5])
    
    # Visualize the symmetry
    print("Visualizing the symmetry...")
    visualize_symmetry(A, permutation, f"Quadratic Symmetry Approximator (Score: {symmetry_score:.6f})")

if __name__ == "__main__":
    main()
