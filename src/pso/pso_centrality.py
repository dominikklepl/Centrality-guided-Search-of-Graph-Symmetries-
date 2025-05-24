"""
Particle Swarm Optimization (PSO) implementation for finding graph symmetries,
enhanced with centrality-based guidance.

This version of PSO uses eigenvector centrality to guide the search,
similar to the centrality-based simulated annealing approach.
"""

import numpy as np
import networkx as nx
from typing import Tuple, Optional


class CentralityParticle:
    """
    A particle in the PSO algorithm, representing a potential permutation solution.
    
    This particle is enhanced with centrality-based guidance to improve search efficiency.
    """
    def __init__(self, n: int, similarity_matrix: np.ndarray, rng: np.random.Generator):
        """
        Initialize a particle with random position and zero velocity.
        
        Args:
            n: Size of the graph (number of nodes)
            similarity_matrix: Matrix of node similarity based on centrality measures
            rng: Random number generator for reproducibility
        """
        # Position is a continuous relaxation of a permutation matrix
        # Initialize with random values and then normalize
        self.n = n
        self.similarity_matrix = similarity_matrix
        
        # Initialize position with bias from centrality similarity
        self.pos = rng.random((n, n)) * (1.0 + similarity_matrix)
        self.pos = self._normalize_position(self.pos)
        
        # Velocity is used to update position
        self.velocity = np.zeros((n, n))
        
        # Personal best position and score
        self.best_pos = self.pos.copy()
        self.best_score = float('inf')
        
        # Current score
        self.score = float('inf')
        
        # For tracking fixed points
        self.fixed_points = 0

    def _normalize_position(self, pos: np.ndarray) -> np.ndarray:
        """
        Normalize position to be closer to a doubly stochastic matrix.
        This helps guide the optimization toward valid permutation matrices.
        
        Args:
            pos: Position matrix to normalize
            
        Returns:
            Normalized position matrix
        """
        # Apply Sinkhorn-Knopp algorithm to make matrix more doubly stochastic
        pos_copy = pos.copy()
        
        # Simple approach: alternate row and column normalization
        for _ in range(5):  # A few iterations are usually sufficient
            # Normalize rows
            row_sums = pos_copy.sum(axis=1, keepdims=True)
            pos_copy = pos_copy / np.maximum(row_sums, 1e-10)
            
            # Normalize columns
            col_sums = pos_copy.sum(axis=0, keepdims=True)
            pos_copy = pos_copy / np.maximum(col_sums, 1e-10)
            
        return pos_copy
    
    def update_velocity(self, 
                        global_best_pos: np.ndarray, 
                        inertia_weight: float, 
                        cognitive_weight: float,
                        social_weight: float,
                        centrality_weight: float,
                        rng: np.random.Generator) -> None:
        """
        Update the particle's velocity based on its current position, 
        personal best, global best, and centrality similarity.
        
        Args:
            global_best_pos: Position of the global best particle
            inertia_weight: Weight of the current velocity (w)
            cognitive_weight: Weight of the cognitive component (c1)
            social_weight: Weight of the social component (c2)
            centrality_weight: Weight of the centrality guidance component
            rng: Random number generator
        """
        # Cognitive component (personal best)
        r1 = rng.random((self.n, self.n))
        cognitive = cognitive_weight * r1 * (self.best_pos - self.pos)
        
        # Social component (global best)
        r2 = rng.random((self.n, self.n))
        social = social_weight * r2 * (global_best_pos - self.pos)
        
        # Centrality guidance component - bias toward high similarity values
        centrality_guidance = centrality_weight * self.similarity_matrix * (1.0 - self.pos)
        
        # Update velocity with inertia and all components
        self.velocity = (inertia_weight * self.velocity + 
                         cognitive + 
                         social + 
                         centrality_guidance)
    
    def update_position(self) -> None:
        """Update the particle's position based on its velocity."""
        self.pos = self.pos + self.velocity
        self.pos = self._normalize_position(self.pos)
    
    def evaluate(self, A: np.ndarray, fixed_point_penalty: float) -> float:
        """
        Evaluate the particle's current position by converting to a permutation
        matrix and computing the symmetry score.
        
        Args:
            A: Adjacency matrix of the graph
            fixed_point_penalty: Penalty weight for fixed points
            
        Returns:
            Symmetry score (lower is better)
        """
        # Convert continuous position to discrete permutation
        P = self.to_permutation_matrix()
        
        # Count fixed points
        self.fixed_points = np.sum(np.diag(P))
        
        # Calculate symmetry score using Frobenius norm
        PAP = P @ A @ P.T
        n = A.shape[0]
        symmetry_score = np.linalg.norm(A - PAP, ord='fro')**2 / (n * (n - 1))
        
        # Apply fixed point penalty if needed
        if self.fixed_points > n / 2:
            symmetry_score += fixed_point_penalty * (self.fixed_points - n / 2)
        
        self.score = symmetry_score
        
        # Update personal best if needed
        if symmetry_score < self.best_score:
            self.best_score = symmetry_score
            self.best_pos = self.pos.copy()
            
        return symmetry_score
    
    def to_permutation_matrix(self) -> np.ndarray:
        """
        Convert continuous position to a discrete permutation matrix
        using the argmax approach (greedy assignment).
        
        Returns:
            Permutation matrix
        """
        n = self.pos.shape[0]
        P = np.zeros_like(self.pos)
        pos_copy = self.pos.copy()
        
        # Greedy assignment - assign rows one by one based on maximum value
        for i in range(n):
            # Find the maximum element in the remaining matrix
            max_idx = np.unravel_index(np.argmax(pos_copy), pos_copy.shape)
            row, col = max_idx
            
            # Assign this element
            P[row, col] = 1
            
            # Set the corresponding row and column to -inf to exclude them from future assignments
            pos_copy[row, :] = -np.inf
            pos_copy[:, col] = -np.inf
        
        return P


class CentralityPSO:
    """
    Particle Swarm Optimization algorithm with centrality-based guidance
    for finding graph symmetries.
    """
    def __init__(self, 
                 A: np.ndarray,
                 n_particles: int = 30,
                 inertia_weight: float = 0.7,
                 cognitive_weight: float = 1.5,
                 social_weight: float = 1.5,
                 centrality_weight: float = 0.5,
                 centrality_division_constant: float = 1.0,
                 centrality_type: str = "eigenvector",
                 fixed_point_penalty: float = 10.0,
                 max_iter: int = 200,
                 patience: int = 20,
                 verbose: bool = False,
                 seed: Optional[int] = None):
        """
        Initialize the PSO optimizer with centrality guidance.
        
        Args:
            A: Adjacency matrix of the graph
            n_particles: Number of particles in the swarm
            inertia_weight: Weight of the current velocity (w)
            cognitive_weight: Weight of the cognitive component (c1)
            social_weight: Weight of the social component (c2)
            centrality_weight: Weight of the centrality component
            centrality_division_constant: Constant for computing centrality similarity
            centrality_type: Type of centrality to use ("eigenvector", "betweenness", "degree", or "clustering")
            fixed_point_penalty: Penalty weight for fixed points
            max_iter: Maximum number of iterations
            patience: Early stopping patience
            verbose: Whether to print progress information
            seed: Random seed for reproducibility
        """
        self.A = A
        self.n = A.shape[0]
        self.n_particles = n_particles
        self.inertia_weight = inertia_weight
        self.cognitive_weight = cognitive_weight
        self.social_weight = social_weight
        self.centrality_weight = centrality_weight
        self.centrality_type = centrality_type
        self.fixed_point_penalty = fixed_point_penalty
        self.max_iter = max_iter
        self.patience = patience
        self.verbose = verbose
        
        # Set random seed if provided
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        else:
            self.rng = np.random.default_rng()
        
        # Compute centrality-based similarity matrix
        self.similarity_matrix = self._compute_similarity_matrix(
            A, centrality_division_constant
        )
            
        # Initialize the swarm
        self.particles = [
            CentralityParticle(self.n, self.similarity_matrix, self.rng) 
            for _ in range(n_particles)
        ]
        
        # Global best position and score
        self.global_best_pos = None
        self.global_best_score = float('inf')
        self.global_best_perm = None
        self.global_best_fixed_points = 0
    
    def _compute_similarity_matrix(self, A: np.ndarray, division_constant: float) -> np.ndarray:
        """
        Compute a similarity matrix based on selected centrality measure of the graph.
        
        Args:
            A: Adjacency matrix of the graph
            division_constant: Constant to avoid division by zero
            
        Returns:
            Similarity matrix based on centrality
        """
        G = nx.from_numpy_array(A)
        
        # Calculate centrality based on selected method
        if self.centrality_type == "eigenvector":
            centrality = nx.eigenvector_centrality_numpy(G)
        elif self.centrality_type == "betweenness":
            centrality = nx.betweenness_centrality(G)
        elif self.centrality_type == "degree":
            centrality = nx.degree_centrality(G)
        elif self.centrality_type == "clustering":
            centrality = nx.clustering(G)
        else:
            # Default to eigenvector centrality if invalid type is specified
            if self.verbose:
                print(f"Warning: Invalid centrality type '{self.centrality_type}'. Using eigenvector centrality.")
            centrality = nx.eigenvector_centrality_numpy(G)
        
        n = len(centrality)
        
        # Convert from dict to array
        centrality_values = np.array([centrality[i] for i in range(n)])
        
        # Create a matrix of absolute differences between centrality values
        diff_matrix = np.abs(centrality_values.reshape(-1, 1) - centrality_values.reshape(1, -1))
        
        # self node similarity needs to be penalized
        np.fill_diagonal(diff_matrix, 10000.0)  # Large value to avoid self-similarity
        
        # Compute similarity as inverse of difference
        similarity_matrix = 1.0 / (division_constant + diff_matrix)
        
        return similarity_matrix
        
    def optimize(self) -> Tuple[np.ndarray, float, int]:
        """
        Run the PSO algorithm to find the best permutation.
        
        Returns:
            Tuple of (best permutation matrix, best score, number of fixed points)
        """
        no_improve_count = 0
        
        # Initial evaluation of all particles
        for particle in self.particles:
            score = particle.evaluate(self.A, self.fixed_point_penalty)
            if score < self.global_best_score:
                self.global_best_score = score
                self.global_best_pos = particle.pos.copy()
                self.global_best_perm = particle.to_permutation_matrix()
                self.global_best_fixed_points = particle.fixed_points
        
        # Main PSO loop
        for iteration in range(self.max_iter):
            # Update each particle
            for particle in self.particles:
                # Update velocity and position
                particle.update_velocity(
                    self.global_best_pos,
                    self.inertia_weight,
                    self.cognitive_weight,
                    self.social_weight,
                    self.centrality_weight,
                    self.rng
                )
                particle.update_position()
                
                # Evaluate new position
                score = particle.evaluate(self.A, self.fixed_point_penalty)
                
                # Update global best if needed
                if score < self.global_best_score:
                    self.global_best_score = score
                    self.global_best_pos = particle.pos.copy()
                    self.global_best_perm = particle.to_permutation_matrix()
                    self.global_best_fixed_points = particle.fixed_points
                    no_improve_count = 0
                    if self.verbose:
                        print(f"Iteration {iteration+1}: New best score {score:.6f}, fixed points {particle.fixed_points}")
                else:
                    no_improve_count += 1
            
            # Early stopping
            if no_improve_count >= self.patience:
                if self.verbose:
                    print(f"Early stopping at iteration {iteration+1}")
                break
                
            # Gradually decrease inertia weight
            self.inertia_weight = max(0.4, self.inertia_weight * 0.99)
                
            if self.verbose and (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration+1}: Best score {self.global_best_score:.6f}")
        
        # Convert global best position to permutation
        P = self.global_best_perm
        
        # Calculate final symmetry score
        n = self.A.shape[0]
        PAP = P @ self.A @ P.T
        final_score = np.linalg.norm(self.A - PAP, ord='fro')**2 / (n * (n - 1))
        
        if self.verbose:
            print(f"Final score: {final_score:.6f}")
            print(f"Fixed points: {self.global_best_fixed_points}")
        
        return P, final_score, self.global_best_fixed_points


def optimize_multiple_runs(A: np.ndarray, 
                          n_runs: int = 3, 
                          seed: Optional[int] = None,
                          **kwargs) -> Tuple[np.ndarray, float, int]:
    """
    Run centrality-guided PSO multiple times with different random initializations
    and return the best result.
    
    Args:
        A: Adjacency matrix of the graph
        n_runs: Number of independent PSO runs
        seed: Random seed for reproducibility
        **kwargs: Additional parameters for CentralityPSO
    
    Returns:
        Tuple of (best permutation matrix, best score, number of fixed points)
    """
    best_perm = None
    best_score = float('inf')
    best_fixed_points = 0
    
    # Set up random number generator for seeds
    if seed is not None:
        rng = np.random.default_rng(seed)
        seeds = rng.integers(0, 2**32, size=n_runs)
    else:
        seeds = [None] * n_runs
    
    for i, run_seed in enumerate(seeds):
        if kwargs.get('verbose', False):
            print(f"Run {i+1}/{n_runs}")
        
        # Create and run optimizer
        optimizer = CentralityPSO(A, seed=run_seed, **kwargs)
        perm, score, fixed_points = optimizer.optimize()
        
        # Update best result if needed
        if score < best_score:
            best_score = score
            best_perm = perm
            best_fixed_points = fixed_points
    
    return best_perm, best_score, best_fixed_points
