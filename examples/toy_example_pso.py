"""
A toy example demonstrating the Particle Swarm Optimization (PSO) algorithm for finding graph symmetries.

This example creates a simple graph with known symmetry structure using the
Lateral Random Model (LRM) and applies PSO to find symmetries.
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
from src.pso.pso import optimize_multiple_runs as optimize_pso  # noqa: E402
from src.pso.pso_centrality import optimize_multiple_runs as optimize_pso_centrality  # noqa: E402
from src.utils.visualization import visualize_multiple_symmetries, permutation_matrix_to_vector  # noqa: E402

def main():
    """Run the PSO algorithms on a test graph."""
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
    
    # Make sure the graph is connected for centrality calculations
    # If not, add a small value to all entries to create weak connections
    if not nx.is_connected(graph):
        print("Graph is not connected. Adding weak connections for centrality calculations.")
        A_mod = A.copy()
        A_mod[A_mod == 0] = 0.001  # Add weak connections
        A_mod[np.diag_indices_from(A_mod)] = 0  # Remove self-loops
    else:
        A_mod = A
    
    print(f"Running standard PSO on a graph with {A.shape[0]} nodes...")
    
    # Run standard PSO algorithm
    start_time = time.time()
    
    # PSO parameters
    pso_params = {
        'n_particles': 30,
        'inertia_weight': 0.7,     # Weight of current velocity 
        'cognitive_weight': 1.5,   # Weight of cognitive component
        'social_weight': 1.5,      # Weight of social component
        'max_iter': 100,           # Maximum number of iterations
        'verbose': True,
        'fixed_point_penalty': 10.0
    }
    
    # Run PSO optimization (standard version)
    P_pso, score_pso, fixed_points_pso = optimize_pso(
        A=A, 
        n_runs=3,
        seed=42,
        **pso_params
    )
    
    pso_time = time.time() - start_time
    print(f"PSO found solution with score {score_pso:.6f} in {pso_time:.2f} seconds")
    print(f"Fixed points: {fixed_points_pso}")
    
    # Run centrality-guided PSO
    print("\nRunning centrality-guided PSO...")
    start_time = time.time()
    
    # Additional centrality parameters
    centrality_pso_params = {
        **pso_params,
        'centrality_weight': 1.0,  # Weight for centrality-based guidance
        'centrality_division_constant': 1.0
    }
    
    # Run PSO optimization (centrality-guided version)
    P_cent_pso, score_cent_pso, fixed_points_cent_pso = optimize_pso_centrality(
        A=A_mod,  # Use the modified adjacency matrix for centrality-guided PSO
        n_runs=3,
        seed=42,
        **centrality_pso_params
    )
    
    # Compute the score on the original adjacency matrix for fair comparison
    n = A.shape[0]
    PAP_cent = P_cent_pso @ A @ P_cent_pso.T
    score_cent_pso = np.linalg.norm(A - PAP_cent, ord='fro')**2 / (n * (n - 1))
    
    cent_pso_time = time.time() - start_time
    print(f"Centrality-guided PSO found solution with score {score_cent_pso:.6f} in {cent_pso_time:.2f} seconds")
    print(f"Fixed points: {fixed_points_cent_pso}")
    
    # Convert permutation matrices to vectors
    perm_pso = permutation_matrix_to_vector(P_pso)
    perm_cent_pso = permutation_matrix_to_vector(P_cent_pso)
    
    # Visualize both results
    print("\nVisualizing the symmetries...")
    visualize_multiple_symmetries(
        A=A,
        permutations=[perm_pso, perm_cent_pso],
        titles=[f"Standard PSO (Score: {score_pso:.6f})", f"Centrality-guided PSO (Score: {score_cent_pso:.6f})"]
    )

if __name__ == "__main__":
    main()
