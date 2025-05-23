#!/usr/bin/env python3

import os
import sys
import numpy as np
import time

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

# Import PSO algorithm
from src.pso.pso import optimize_multiple_runs

def main():
    """Test PSO with argmax approach on a small example graph."""
    # Create a simple test graph
    n = 20  # Number of nodes
    np.random.seed(42)  # For reproducibility
    
    # Create a random adjacency matrix
    A = np.random.rand(n, n)
    A = (A + A.T) / 2  # Make it symmetric
    np.fill_diagonal(A, 0)  # No self-loops
    
    print(f"Created test graph with {n} nodes")
    
    # Run PSO with argmax approach
    print("Running PSO with argmax approach...")
    start_time = time.time()
    
    # PSO parameters
    pso_params = {
        'n_particles': 10,
        'inertia_weight': 0.7,
        'cognitive_weight': 1.5,
        'social_weight': 1.5,
        'fixed_point_penalty': 10.0,
        'max_iter': 50,
        'patience': 10,
        'verbose': True
    }
    
    # Run PSO
    P, score, fixed_points = optimize_multiple_runs(
        A, 
        n_runs=2,
        seed=42,
        **pso_params
    )
    
    elapsed_time = time.time() - start_time
    
    # Convert permutation matrix to permutation vector
    perm = np.where(P == 1)[1]
    
    print(f"\nPSO completed in {elapsed_time:.2f} seconds")
    print(f"Final score: {score:.6f}")
    print(f"Fixed points: {fixed_points}")
    print(f"Permutation: {perm}")
    
    # Check if permutation is valid
    is_valid = len(perm) == n and len(set(perm)) == n
    print(f"Is permutation valid: {is_valid}")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
