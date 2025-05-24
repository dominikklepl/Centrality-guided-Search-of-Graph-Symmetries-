"""
Ant Colony Optimization (ACO) implementation for finding graph symmetries,
enhanced with centrality-based guidance.

This version of ACO uses eigenvector centrality to guide the search.
"""

import numpy as np
import networkx as nx
from typing import Tuple, List, Optional


class CentralityAnt:
    """
    An ant in the ACO algorithm, responsible for constructing permutation solutions.
    This version is enhanced with centrality-based guidance.
    """
    def __init__(self, n: int, rng: np.random.Generator):
        """
        Initialize an ant for constructing a permutation of size n.
        
        Args:
            n: Size of the graph (number of nodes)
            rng: Random number generator for reproducibility
        """
        self.n = n
        self.rng = rng
        self.permutation = None
        self.score = float('inf')
        self.fixed_points = 0
        
    def construct_solution(self, pheromone: np.ndarray, heuristic: np.ndarray, 
                          centrality_similarity: np.ndarray,
                          alpha: float, beta: float, gamma: float) -> np.ndarray:
        """
        Construct a permutation solution guided by pheromone levels,
        heuristic information, and centrality similarity.
        
        Args:
            pheromone: Pheromone matrix indicating the desirability of each mapping
            heuristic: Heuristic matrix providing problem-specific guidance
            centrality_similarity: Similarity matrix based on node centralities
            alpha: Importance of pheromone (exploitation)
            beta: Importance of heuristic information (exploration)
            gamma: Importance of centrality similarity
            
        Returns:
            Permutation matrix
        """
        # Initialize permutation matrix
        permutation_matrix = np.zeros((self.n, self.n), dtype=np.int8)
        
        # Keep track of available nodes
        available_rows = list(range(self.n))
        available_cols = list(range(self.n))
        
        # Construct solution step by step
        for _ in range(self.n):
            if not available_rows:
                break
                
            # Choose the next mapping based on pheromone, heuristic, and centrality
            probabilities = self._calculate_probabilities(
                pheromone, heuristic, centrality_similarity,
                available_rows, available_cols, alpha, beta, gamma
            )
            
            # Select row and column based on probabilities
            selection_idx = self.rng.choice(len(probabilities), p=probabilities)
            row, col = available_rows[selection_idx // len(available_cols)], available_cols[selection_idx % len(available_cols)]
            
            # Add to permutation
            permutation_matrix[row, col] = 1
            
            # Remove assigned row and column
            available_rows.remove(row)
            available_cols.remove(col)
        
        self.permutation = permutation_matrix
        return permutation_matrix
    
    def _calculate_probabilities(self, pheromone: np.ndarray, heuristic: np.ndarray,
                               centrality_similarity: np.ndarray,
                               available_rows: List[int], available_cols: List[int],
                               alpha: float, beta: float, gamma: float) -> np.ndarray:
        """
        Calculate selection probabilities for the next mapping.
        
        Args:
            pheromone: Pheromone matrix
            heuristic: Heuristic matrix
            centrality_similarity: Similarity matrix based on node centralities
            available_rows: List of available rows
            available_cols: List of available columns
            alpha: Pheromone importance factor
            beta: Heuristic importance factor
            gamma: Centrality similarity importance factor
            
        Returns:
            Array of probabilities for each possible mapping
        """
        # Calculate scores for all combinations of available rows and columns
        scores = []
        for row in available_rows:
            for col in available_cols:
                # Combine pheromone, heuristic, and centrality information
                score = ((pheromone[row, col] ** alpha) * 
                        (heuristic[row, col] ** beta) * 
                        (centrality_similarity[row, col] ** gamma))
                scores.append(score)
        
        # Convert to probabilities
        scores = np.array(scores)
        
        # Handle case where all scores are 0
        if np.sum(scores) == 0:
            return np.ones(len(scores)) / len(scores)  # Uniform distribution
            
        # Normalize to get probabilities
        probabilities = scores / np.sum(scores)
        return probabilities
    
    def evaluate(self, A: np.ndarray, fixed_point_penalty: float) -> float:
        """
        Evaluate the quality of the constructed permutation.
        
        Args:
            A: Adjacency matrix of the graph
            fixed_point_penalty: Penalty weight for fixed points
            
        Returns:
            Symmetry score (lower is better)
        """
        if self.permutation is None:
            return float('inf')
            
        # Calculate symmetry score using Frobenius norm
        P = self.permutation
        PAP = P @ A @ P.T
        n = A.shape[0]
        symmetry_score = np.linalg.norm(A - PAP, ord='fro')**2 / (n * (n - 1))
        
        # Count fixed points
        self.fixed_points = np.sum(np.diag(P))
        
        # Apply fixed point penalty if needed
        if self.fixed_points > n / 2:
            symmetry_score += fixed_point_penalty * (self.fixed_points - n / 2)
        
        self.score = symmetry_score
        return symmetry_score


class CentralityACO:
    """
    Ant Colony Optimization algorithm with centrality-based guidance
    for finding graph symmetries.
    """
    def __init__(self, 
                 A: np.ndarray,
                 n_ants: int = 20,
                 alpha: float = 1.0,
                 beta: float = 2.0,
                 gamma: float = 1.0,
                 rho: float = 0.5,
                 centrality_division_constant: float = 1.0,
                 centrality_type: str = "eigenvector",
                 fixed_point_penalty: float = 10.0,
                 max_iter: int = 100,
                 patience: int = 20,
                 verbose: bool = False,
                 seed: Optional[int] = None):
        """
        Initialize the ACO optimizer with centrality guidance.
        
        Args:
            A: Adjacency matrix of the graph
            n_ants: Number of ants in the colony
            alpha: Pheromone importance factor (exploitation)
            beta: Heuristic importance factor (exploration)
            gamma: Centrality similarity importance factor
            rho: Pheromone evaporation rate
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
        self.n_ants = n_ants
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.rho = rho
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
            
        # Initialize pheromone matrix
        self.tau_0 = 1.0 / self.n  # Initial pheromone level
        self.pheromone = np.ones((self.n, self.n)) * self.tau_0
        
        # Initialize heuristic matrix - inverse of node degree differences
        self.heuristic = self._calculate_heuristic()
        
        # Compute centrality-based similarity matrix
        self.centrality_similarity = self._compute_centrality_similarity(
            A, centrality_division_constant
        )
        
        # Initialize ants
        self.ants = [CentralityAnt(self.n, self.rng) for _ in range(n_ants)]
        
        # Best solution found so far
        self.best_permutation = None
        self.best_score = float('inf')
        self.best_fixed_points = 0
    
    def _calculate_heuristic(self) -> np.ndarray:
        """
        Calculate heuristic matrix based on node degrees.
        
        The heuristic encourages mapping nodes with similar degrees.
        
        Returns:
            Heuristic matrix
        """
        # Calculate node degrees
        degrees = np.sum(self.A, axis=0)
        
        # Create a matrix of degree differences
        degree_diff = np.abs(degrees.reshape(-1, 1) - degrees.reshape(1, -1))
        
        # Convert to a heuristic (smaller differences give higher values)
        heuristic = 1.0 / (1.0 + degree_diff)
        
        return heuristic
    
    def _compute_centrality_similarity(self, A: np.ndarray, division_constant: float) -> np.ndarray:
        """
        Compute a similarity matrix based on the selected centrality measure of the graph.
        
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
        np.fill_diagonal(diff_matrix, 10000.0)  # Avoid self-comparison
        
        # Compute similarity as inverse of difference
        similarity_matrix = 1.0 / (division_constant + diff_matrix)
        
        return similarity_matrix
    
    def optimize(self) -> Tuple[np.ndarray, float, int]:
        """
        Run the centrality-guided ACO algorithm to find the best permutation.
        
        Returns:
            Tuple of (best permutation matrix, best score, number of fixed points)
        """
        no_improve_count = 0
        
        # Main ACO loop
        for iteration in range(self.max_iter):
            # Deploy all ants to construct solutions
            for ant in self.ants:
                ant.construct_solution(
                    self.pheromone, 
                    self.heuristic,
                    self.centrality_similarity,
                    self.alpha, 
                    self.beta,
                    self.gamma
                )
                ant.evaluate(self.A, self.fixed_point_penalty)
                
                # Update best solution if needed
                if ant.score < self.best_score:
                    self.best_score = ant.score
                    self.best_permutation = ant.permutation.copy()
                    self.best_fixed_points = ant.fixed_points
                    no_improve_count = 0
                    if self.verbose:
                        print(f"Iteration {iteration+1}: New best score {ant.score:.6f}, fixed points {ant.fixed_points}")
                else:
                    no_improve_count += 1
            
            # Evaporate pheromones
            self.pheromone *= (1 - self.rho)
            
            # Add new pheromones based on ant solutions
            for ant in self.ants:
                if ant.permutation is not None and ant.score < float('inf'):
                    # Amount of pheromone to deposit depends on solution quality
                    delta_tau = 1.0 / (1.0 + ant.score)
                    self.pheromone += delta_tau * ant.permutation
            
            # Ensure pheromone levels are within bounds
            self.pheromone = np.clip(self.pheromone, 0.1 * self.tau_0, 10.0 * self.tau_0)
            
            # Early stopping
            if no_improve_count >= self.patience:
                if self.verbose:
                    print(f"Early stopping at iteration {iteration+1}")
                break
                
            if self.verbose and (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration+1}: Best score {self.best_score:.6f}")
        
        # Calculate final symmetry score
        if self.best_permutation is None:
            # If no solution was found, return a random permutation
            P = np.zeros((self.n, self.n))
            perm = np.random.permutation(self.n)
            P[np.arange(self.n), perm] = 1
            self.best_permutation = P
            
            # Recalculate score
            PAP = P @ self.A @ P.T
            final_score = np.linalg.norm(self.A - PAP, ord='fro')**2 / (self.n * (self.n - 1))
            self.best_score = final_score
            self.best_fixed_points = np.sum(np.diag(P))
        else:
            final_score = self.best_score
        
        if self.verbose:
            print(f"Final score: {final_score:.6f}")
            print(f"Fixed points: {self.best_fixed_points}")
        
        return self.best_permutation, final_score, self.best_fixed_points


def optimize_multiple_runs(A: np.ndarray, 
                          n_runs: int = 3, 
                          seed: Optional[int] = None,
                          **kwargs) -> Tuple[np.ndarray, float, int]:
    """
    Run centrality-guided ACO multiple times with different random initializations
    and return the best result.
    
    Args:
        A: Adjacency matrix of the graph
        n_runs: Number of independent ACO runs
        seed: Random seed for reproducibility
        **kwargs: Additional parameters for CentralityACO
    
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
        optimizer = CentralityACO(A, seed=run_seed, **kwargs)
        perm, score, fixed_points = optimizer.optimize()
        
        # Update best result if needed
        if score < best_score:
            best_score = score
            best_perm = perm
            best_fixed_points = fixed_points
    
    return best_perm, best_score, best_fixed_points
