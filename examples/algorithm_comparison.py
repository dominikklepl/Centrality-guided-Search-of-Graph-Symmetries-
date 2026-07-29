"""
A comparison of different algorithms for finding graph symmetries.

This example creates a simple graph with known symmetry structure using the
Lateral Random Model (LRM) and applies multiple algorithms to find symmetries:
- Random permutation (baseline)
- Simulated Annealing (SA)
- Particle Swarm Optimization (PSO)
- Ant Colony Optimization (ACO)
- BASIN (Bilinear Approximate Symmetry INference)
- QSA (Quadratic Symmetry Approximator)

The results are compared in terms of symmetry score, fixed points, and execution time.
"""

import os
import sys
import time
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

# Import algorithms
from src.data.graph_sampling import sample_erdos_renyi, sample_lateral_random_model  # noqa: E402
from src.annealing.sa_eigenvector_two_step import annealing  # noqa: E402
from src.pso.pso_centrality import optimize_multiple_runs as optimize_pso  # noqa: E402
from src.aco.aco import optimize_multiple_runs as optimize_aco  # noqa: E402
from src.basin.opt import BASIN, multi_restart  # noqa: E402
from src.qsa.opt import QSA  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from src.utils.visualization import (  # noqa: E402
    permutation_matrix_to_vector,
    visualize_multiple_symmetries,
    compute_symmetry_score,
)


def generate_random_permutation(n, seed=None):
    """Generate a random permutation matrix."""
    if seed is not None:
        np.random.seed(seed)
    perm = np.random.permutation(n)
    P = np.zeros((n, n))
    P[np.arange(n), perm] = 1
    return P


def main():
    """Compare different algorithms for finding graph symmetries."""
    # Create a random graph for testing
    print("Creating test graph...")

    # Global parameter for number of iterations to ensure fair comparison
    N_ITERS = 30000
    print(f"Using {N_ITERS} iterations for all algorithms")

    # Ensure figures directory exists
    figures_dir = os.path.join(PROJECT_ROOT, "figures")
    if not os.path.exists(figures_dir):
        os.makedirs(figures_dir)
        print(f"Created directory: {figures_dir}")

    graph = sample_erdos_renyi(num_nodes=100, edge_density=0.5, seed=42)
    # graph = sample_lateral_random_model(
    #     num_nodes=20, base_density=0.3, symmetry_density=0.1, seed=42
    # )
    graph = sample_lateral_random_model(
        num_nodes=100, base_density=0.15, symmetry_density=0.25, seed=42
    )

    # Convert to adjacency matrix
    A = nx.to_numpy_array(graph)

    n = A.shape[0]
    print(f"Graph has {n} nodes and {graph.number_of_edges()} edges")

    results = []
    permutations = []
    titles = []

    # 1. Random permutation (baseline)
    print("\n1. Running random permutation...")
    start_time = time.time()

    P_random = generate_random_permutation(n, seed=42)
    random_time = time.time() - start_time

    # Calculate symmetry score
    score_random = compute_symmetry_score(A, P_random)
    fixed_points_random = np.sum(np.diag(P_random))

    perm_random = permutation_matrix_to_vector(P_random)

    results.append(
        {
            "algorithm": "Random",
            "score": score_random,
            "fixed_points": fixed_points_random,
            "time": random_time,
        }
    )
    permutations.append(perm_random)
    titles.append(f"Random (Score: {score_random:.6f})")

    print(f"Random permutation score: {score_random:.6f}")
    print(f"Fixed points: {fixed_points_random}")
    print(f"Time taken: {random_time:.4f} seconds")

    # 2. Simulated Annealing
    print("\n2. Running Simulated Annealing...")
    start_time = time.time()

    perm_sa, score_sa = annealing(
        A, steps=N_ITERS, temp=1.9,
        division_constant=0.9986820982818257,
        probability_constant=0.031,
        centrality_type="clustering",
        runs=3
    )
    sa_time = time.time() - start_time

    # Convert permutation vector to matrix
    P_sa = np.zeros((n, n))
    P_sa[np.arange(n), perm_sa] = 1

    # Recalculate score and count fixed points
    fixed_points_sa = sum(i == p for i, p in enumerate(perm_sa))

    results.append(
        {
            "algorithm": "Simulated Annealing",
            "score": score_sa,
            "fixed_points": fixed_points_sa,
            "time": sa_time,
        }
    )
    permutations.append(perm_sa)
    titles.append(f"SA (Score: {score_sa:.6f})")

    print(f"Simulated Annealing score: {score_sa:.6f}")
    print(f"Fixed points: {fixed_points_sa}")
    print(f"Time taken: {sa_time:.4f} seconds")

    # 3. Particle Swarm Optimization
    print("\n3. Running PSO...")
    start_time = time.time()

    # PSO parameters
    pso_params = {
        "n_particles": 100,
        "inertia_weight": 0.7,
        "cognitive_weight": 1.5,
        "social_weight": 1.5,
        "max_iter": N_ITERS,
        "verbose": False,
    }

    P_pso, score_pso, fixed_points_pso = optimize_pso(
        A=A, n_runs=2, seed=42, **pso_params
    )

    pso_time = time.time() - start_time

    perm_pso = permutation_matrix_to_vector(P_pso)

    results.append(
        {
            "algorithm": "PSO",
            "score": score_pso,
            "fixed_points": fixed_points_pso,
            "time": pso_time,
        }
    )
    permutations.append(perm_pso)
    titles.append(f"PSO (Score: {score_pso:.6f})")

    print(f"PSO score: {score_pso:.6f}")
    print(f"Fixed points: {fixed_points_pso}")
    print(f"Time taken: {pso_time:.4f} seconds")

    # 4. Ant Colony Optimization
    print("\n4. Running ACO...")
    start_time = time.time()

    # ACO parameters
    aco_params = {
        "n_ants": 100,
        "alpha": 0.5,
        "rho": 0.5,
        "max_iter": N_ITERS,
        "verbose": False,
    }

    P_aco, score_aco, fixed_points_aco = optimize_aco(
        A=A, n_runs=2, seed=42, **aco_params
    )

    aco_time = time.time() - start_time

    perm_aco = permutation_matrix_to_vector(P_aco)

    results.append(
        {
            "algorithm": "ACO",
            "score": score_aco,
            "fixed_points": fixed_points_aco,
            "time": aco_time,
        }
    )
    permutations.append(perm_aco)
    titles.append(f"ACO (Score: {score_aco:.6f})")

    print(f"ACO score: {score_aco:.6f}")
    print(f"Fixed points: {fixed_points_aco}")
    print(f"Time taken: {aco_time:.4f} seconds")

    # 5. BASIN
    print("\n5. Running BASIN...")
    start_time = time.time()

    # BASIN parameters
    opt = BASIN(
        A=np.zeros((1, 1)),  # Placeholder, will be reset below
        m=4000,
        gamma=0.0501103393315655,
        learning_rate=0.0019081066374075036,
        fixed_point_penalty_weight=389.6027008716783,
        beta=5.356129271916843,
        max_iter=N_ITERS,
        early_stopping_patience=100,
        eval_mode="hungarian",
        lambda_l2=0.0,
        lambda_ortho=0.0,
        use_GPU=True,
        verbose=True,
    )
    opt.reset(A)

    P_basin, score_basin, _ = multi_restart(
        optimizer=opt,
        num_restarts=10,
        verbose=False,
    )

    basin_time = time.time() - start_time

    # Count fixed points
    fixed_points_basin = np.sum(np.diag(P_basin))

    perm_basin = permutation_matrix_to_vector(P_basin)

    results.append(
        {
            "algorithm": "BASIN",
            "score": score_basin,
            "fixed_points": fixed_points_basin,
            "time": basin_time,
        }
    )
    permutations.append(perm_basin)
    titles.append(f"BASIN (Score: {score_basin:.6f})")

    print(f"BASIN score: {score_basin:.6f}")
    print(f"Fixed points: {fixed_points_basin}")
    print(f"Time taken: {basin_time:.4f} seconds")

    # 6. Quadratic Symmetry Approximator (QSA)
    print("\n6. Running QSA...")
    start_time = time.time()

    # Initialize the QSA solver
    qsa = QSA(
        max_iter=N_ITERS,  # Maximum number of Frank-Wolfe iterations
        tol=1e-8,         # Convergence tolerance
        rng=42,           # Random seed for reproducibility
        verbose=False     # Don't show progress bar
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
    row_ind, col_ind = linear_sum_assignment(-P_ds)  # Negative for maximization
    
    # Create permutation matrix
    P_qsa = np.zeros((n, n))
    P_qsa[row_ind, col_ind] = 1
    
    qsa_time = time.time() - start_time
    
    # Calculate symmetry score
    score_qsa = compute_symmetry_score(A, P_qsa)
    
    # Count fixed points
    fixed_points_qsa = np.sum(np.diag(P_qsa))
    
    perm_qsa = permutation_matrix_to_vector(P_qsa)
    
    results.append(
        {
            "algorithm": "QSA",
            "score": score_qsa,
            "fixed_points": fixed_points_qsa,
            "time": qsa_time,
        }
    )
    permutations.append(perm_qsa)
    titles.append(f"QSA (Score: {score_qsa:.6f})")
    
    print(f"QSA score: {score_qsa:.6f}")
    print(f"Fixed points: {fixed_points_qsa}")
    print(f"Time taken: {qsa_time:.4f} seconds")

    # Display summary
    print("\nSummary of results:")
    print("------------------")
    print(f"{'Algorithm':<20} {'Score':<10} {'Fixed Points':<15} {'Time (s)':<10}")
    print("-" * 55)

    for result in results:
        print(
            f"{result['algorithm']:<20} {result['score']:<10.6f} {result['fixed_points']:<15} {result['time']:<10.4f}"
        )

    # Visualize all results
    print("\nVisualizing the symmetries...")

    # Create individual figures first for symmetry visualizations
    fig_symmetries = visualize_multiple_symmetries(
        A=A, permutations=permutations, titles=titles, figsize=(20, 6)
    )

    # Save individual symmetry plot
    symmetries_filepath = os.path.join(figures_dir, "single_comparison_graphview.png")
    fig_symmetries.savefig(symmetries_filepath, dpi=300, bbox_inches="tight")
    print(f"Saved symmetries visualization to: {symmetries_filepath}")

    # Create comparison chart figure - wider format for better layout in combined figure
    fig_comparison = plt.figure(figsize=(16, 5))

    # Sort results by score
    sorted_results = sorted(results, key=lambda x: x["score"])

    algorithms = [r["algorithm"] for r in sorted_results]
    scores = [r["score"] for r in sorted_results]
    times = [r["time"] for r in sorted_results]

    x = np.arange(len(algorithms))
    width = 0.35

    ax1 = fig_comparison.add_subplot(111)

    # Bar chart for scores with darker blue color
    ax1.bar(
        x - width / 2, scores, width, label="Score (lower is better)", color="#0066cc"
    )
    ax1.set_ylabel("Symmetry Score", color="black")
    ax1.tick_params(axis="y", labelcolor="black")

    # Twin the axes for execution time
    ax2 = ax1.twinx()
    ax2.bar(x + width / 2, times, width, label="Execution Time (s)", color="#ff9933")
    ax2.set_ylabel("Execution Time (seconds)", color="black")
    ax2.tick_params(axis="y", labelcolor="black")

    # Add labels and title
    ax1.set_xlabel("Algorithm", fontsize=12, fontweight="bold")
    ax1.set_title(
        "Comparison of Graph Symmetry Algorithms", fontsize=14, fontweight="bold"
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(algorithms, fontsize=11)

    # Make tick labels darker and larger
    ax1.tick_params(axis="both", labelsize=10)
    ax2.tick_params(axis="both", labelsize=10)

    # Add legend with better visibility
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=10)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=10)

    plt.tight_layout()

    # Save the comparison chart
    comparison_filepath = os.path.join(figures_dir, "single_comparison_scoretime.png")
    fig_comparison.savefig(comparison_filepath, dpi=300, bbox_inches="tight")
    print(f"Saved comparison chart to: {comparison_filepath}")

    # Close all figures without displaying them
    plt.close("all")


if __name__ == "__main__":
    main()
