"""
A toy example demonstrating the Ant Colony Optimization (ACO) algorithm 
for finding graph symmetries.

This example creates a simple graph with known symmetry structure using the
Lateral Random Model (LRM) and applies both standard ACO and 
centrality-guided ACO to find symmetries.
"""

import os
import sys
import time
import numpy as np
import networkx as nx

# Add project root to path for importing
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import ACO implementations
from src.aco.aco import AntColonyOptimizer
from src.aco.aco_centrality import CentralityACO
from src.data.graph_sampling import sample_lateral_random_model
from src.utils.visualization import permutation_matrix_to_vector, visualize_multiple_symmetries

def main():
    # Create a simple graph with some symmetry using LRM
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
    
    print(f"Running standard ACO on a graph with {A.shape[0]} nodes...")
    start_time = time.time()
    
    # Run standard ACO
    aco = AntColonyOptimizer(
        A=A,
        n_ants=20,
        alpha=1.0,
        beta=2.0,
        rho=0.5,
        fixed_point_penalty=5.0,
        max_iter=100,
        verbose=True,
        seed=42
    )
    
    P_aco, score_aco, fixed_points_aco = aco.optimize()
    perm_aco = permutation_matrix_to_vector(P_aco)
    
    aco_time = time.time() - start_time
    print(f"ACO found solution with score {score_aco:.6f} in {aco_time:.2f} seconds")
    print(f"Permutation: {perm_aco}")
    print(f"Fixed points: {fixed_points_aco}")
    
    # Run centrality-guided ACO
    print("\nRunning centrality-guided ACO...")
    start_time = time.time()
    
    cent_aco = CentralityACO(
        A=A_mod,
        n_ants=20,
        alpha=1.0,
        beta=2.0,
        gamma=1.0,  # Weight for centrality
        rho=0.5,
        centrality_division_constant=1.0,
        fixed_point_penalty=5.0,
        max_iter=100,
        verbose=True,
        seed=42
    )
    
    P_cent_aco, score_cent_aco, fixed_points_cent_aco = cent_aco.optimize()
    perm_cent_aco = permutation_matrix_to_vector(P_cent_aco)
    
    # Calculate the score on the original adjacency matrix for fair comparison
    n = A.shape[0]
    PAP_cent = P_cent_aco @ A @ P_cent_aco.T
    score_cent_aco_recalc = np.linalg.norm(A - PAP_cent, ord='fro')**2 / (n * (n - 1))
    
    cent_aco_time = time.time() - start_time
    print(f"Centrality-guided ACO found solution with score {score_cent_aco_recalc:.6f} in {cent_aco_time:.2f} seconds")
    print(f"Permutation: {perm_cent_aco}")
    print(f"Fixed points: {fixed_points_cent_aco}")
    
    # Visualize results using our multiple symmetries visualization
    visualize_multiple_symmetries(
        A=A,
        permutations=[perm_aco, perm_cent_aco],
        titles=[f"Standard ACO (Score: {score_aco:.6f})", f"Centrality-guided ACO (Score: {score_cent_aco_recalc:.6f})"]
    )

if __name__ == "__main__":
    main()
