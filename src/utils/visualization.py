"""
Visualization utilities for graph symmetries.

This module provides functions for visualizing graphs and their symmetries.
"""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from typing import List, Union, Optional, Tuple


def permutation_matrix_to_vector(P: np.ndarray) -> np.ndarray:
    """
    Convert a permutation matrix to a permutation vector.
    
    Args:
        P: Permutation matrix of shape (n, n)
        
    Returns:
        Permutation vector of shape (n,)
    """
    n = P.shape[0]
    perm = np.zeros(n, dtype=int)
    for i in range(n):
        perm[i] = np.argmax(P[i])
    return perm


def visualize_symmetry(A: np.ndarray, 
                      permutation: Union[np.ndarray, List[int]], 
                      title: str,
                      pos: Optional[dict] = None,
                      figsize: Tuple[int, int] = (12, 6),
                      seed: int = 42) -> None:
    """
    Visualize a graph and its symmetry.
    
    Args:
        A: Adjacency matrix of the graph
        permutation: Permutation vector or matrix. If matrix, it will be converted to vector
        title: Title for the visualization
        pos: Optional node positions dictionary. If None, spring_layout will be used
        figsize: Figure size tuple (width, height)
        seed: Random seed for layout generation if pos is None
        
    Note:
        Node colors in the visualization:
        - Red: Fixed points (nodes that map to themselves)
        - Orange: Incorrectly swapped nodes (nodes involved in edge mappings that don't preserve the graph structure)
        - Light green: Correctly swapped nodes (nodes involved only in valid edge mappings)
        
        Edge colors:
        - Black: Preserved edges (edges that map to existing edges)
        - Red: Non-preserved edges (edges that map to non-edges)
    """
    # Convert permutation matrix to vector if needed
    if isinstance(permutation, np.ndarray) and permutation.ndim == 2:
        permutation = permutation_matrix_to_vector(permutation)
    
    n = A.shape[0]
    G = nx.from_numpy_array(A)
    
    # Create a layout that respects the symmetry if not provided
    if pos is None:
        pos = nx.spring_layout(G, seed=seed)
    
    # Plot original graph
    plt.figure(figsize=figsize)
    
    plt.subplot(121)
    nx.draw(G, pos, with_labels=True, node_color='lightblue', 
            node_size=500, font_weight='bold', font_size=12)
    plt.title("Original Graph")
    
    # Plot transformed graph
    plt.subplot(122)
    
    # Prepare edge colors to highlight changes
    edge_colors = []
    
    # Create mapping from original to permuted
    perm_G = nx.Graph()
    for i in range(n):
        perm_G.add_node(i)
    
    for i in range(n):
        for j in range(i+1, n):
            if A[i, j] == 1:
                # If edge exists in original graph
                perm_i, perm_j = permutation[i], permutation[j]
                perm_G.add_edge(i, j)
                if A[perm_i, perm_j] == 1:
                    edge_colors.append('black')  # Edge preserved
                else:
                    edge_colors.append('red')    # Edge not preserved
    
    # Compute permuted positions
    perm_pos = {i: pos[permutation[i]] for i in range(n)}
    
    # Prepare node colors: 
    # - red for fixed points
    # - orange for incorrectly swapped nodes (nodes involved in incorrect mappings)
    # - lightgreen for correctly swapped nodes
    
    # First identify nodes that are part of incorrect edge mappings
    incorrect_nodes = set()
    for i in range(n):
        for j in range(i+1, n):
            if A[i, j] == 1:  # If edge exists in original graph
                perm_i, perm_j = permutation[i], permutation[j]
                if A[perm_i, perm_j] != 1:  # Edge not preserved
                    incorrect_nodes.add(i)
                    incorrect_nodes.add(j)
    
    # Now assign colors to nodes
    node_colors = []
    for i in range(n):
        if i == permutation[i]:  # Fixed point
            node_colors.append('red')
        elif i in incorrect_nodes:  # Part of an incorrect mapping
            node_colors.append('orange')
        else:  # Correctly swapped
            node_colors.append('lightgreen')
    
    # Draw permuted graph
    nx.draw(perm_G, perm_pos, with_labels=True, 
            node_color=node_colors, edge_color=edge_colors,
            node_size=500, font_weight='bold', font_size=12)
    
    # Add a legend for node colors
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Fixed Points'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='orange', markersize=10, label='Incorrectly Swapped'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='lightgreen', markersize=10, label='Correctly Swapped'),
        Line2D([0], [0], color='black', lw=2, label='Preserved Edge'),
        Line2D([0], [0], color='red', lw=2, label='Non-preserved Edge')
    ]
    plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.35, 1))
    
    plt.title(f"{title}\nFixed points: {sum(i == p for i, p in enumerate(permutation))}")
    plt.tight_layout()
    plt.show()


def visualize_multiple_symmetries(A: np.ndarray, 
                                 permutations: List[Union[np.ndarray, List[int]]],
                                 titles: List[str],
                                 figsize: Tuple[int, int] = (15, 10),
                                 seed: int = 42) -> plt.Figure:
    """
    Visualize a graph and multiple symmetries side by side.
    
    Args:
        A: Adjacency matrix of the graph
        permutations: List of permutation vectors or matrices
        titles: List of titles for each permutation
        figsize: Figure size tuple (width, height)
        seed: Random seed for layout generation
        
    Returns:
        The matplotlib figure object
        
    Note:
        Node colors in the visualization:
        - Red: Fixed points (nodes that map to themselves)
        - Orange: Incorrectly swapped nodes (nodes involved in edge mappings that don't preserve the graph structure)
        - Light green: Correctly swapped nodes (nodes involved only in valid edge mappings)
        
        Edge colors:
        - Black: Preserved edges (edges that map to existing edges)
        - Red: Non-preserved edges (edges that map to non-edges)
    """
    if len(permutations) != len(titles):
        raise ValueError("Number of permutations must match number of titles")
    
    n = A.shape[0]
    G = nx.from_numpy_array(A)
    
    # Create a layout that respects the symmetry
    pos = nx.spring_layout(G, seed=seed)
    
    # Create a figure with 1 row and len(permutations)+1 columns
    fig, axes = plt.subplots(1, len(permutations) + 1, figsize=figsize)
    
    # Plot original graph
    ax = axes[0]
    nx.draw(G, pos, with_labels=True, node_color='lightblue', 
            node_size=500, font_weight='bold', font_size=12, ax=ax)
    ax.set_title("Original Graph")
    
    # Plot each permutation
    for i, (permutation, title) in enumerate(zip(permutations, titles)):
        # Convert permutation matrix to vector if needed
        if isinstance(permutation, np.ndarray) and permutation.ndim == 2:
            permutation = permutation_matrix_to_vector(permutation)
        
        ax = axes[i + 1]
        
        # Prepare edge colors to highlight changes
        edge_colors = []
        
        # Create mapping from original to permuted
        perm_G = nx.Graph()
        for j in range(n):
            perm_G.add_node(j)
        
        for j in range(n):
            for k in range(j+1, n):
                if A[j, k] == 1:
                    # If edge exists in original graph
                    perm_j, perm_k = permutation[j], permutation[k]
                    perm_G.add_edge(j, k)
                    if A[perm_j, perm_k] == 1:
                        edge_colors.append('black')  # Edge preserved
                    else:
                        edge_colors.append('red')    # Edge not preserved
        
        # Compute permuted positions
        perm_pos = {j: pos[permutation[j]] for j in range(n)}
        
        # Prepare node colors: 
        # - red for fixed points
        # - orange for incorrectly swapped nodes (nodes involved in incorrect mappings)
        # - lightgreen for correctly swapped nodes
        
        # First identify nodes that are part of incorrect edge mappings
        incorrect_nodes = set()
        for j in range(n):
            for k in range(j+1, n):
                if A[j, k] == 1:  # If edge exists in original graph
                    perm_j, perm_k = permutation[j], permutation[k]
                    if A[perm_j, perm_k] != 1:  # Edge not preserved
                        incorrect_nodes.add(j)
                        incorrect_nodes.add(k)
        
        # Now assign colors to nodes
        node_colors = []
        for j in range(n):
            if j == permutation[j]:  # Fixed point
                node_colors.append('red')
            elif j in incorrect_nodes:  # Part of an incorrect mapping
                node_colors.append('orange')
            else:  # Correctly swapped
                node_colors.append('lightgreen')
        
        # Draw permuted graph
        nx.draw(perm_G, perm_pos, with_labels=True, 
                node_color=node_colors, edge_color=edge_colors,
                node_size=500, font_weight='bold', font_size=12, ax=ax)
        
        # Add a legend for node colors if this is the last subplot
        if i == len(permutations) - 1:
            from matplotlib.lines import Line2D
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Fixed Points'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor='orange', markersize=10, label='Incorrectly Swapped'),
                Line2D([0], [0], marker='o', color='w', markerfacecolor='lightgreen', markersize=10, label='Correctly Swapped'),
                Line2D([0], [0], color='black', lw=2, label='Preserved Edge'),
                Line2D([0], [0], color='red', lw=2, label='Non-preserved Edge')
            ]
            ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.35, 1))
        
        ax.set_title(f"{title}\nFixed points: {sum(j == p for j, p in enumerate(permutation))}")
    
    plt.tight_layout()
    return fig


def is_valid_permutation_matrix(P: np.ndarray) -> bool:
    """
    Check if P is a valid permutation matrix.
    
    Args:
        P: Matrix to check
        
    Returns:
        True if P is a valid permutation matrix, False otherwise
    """
    # Check if P is a square matrix
    n = P.shape[0]
    if P.shape != (n, n):
        return False
    
    # Check if all entries are 0 or 1
    if not np.all(np.logical_or(P == 0, P == 1)):
        return False
    
    # Check if each row sums to 1
    if not np.all(np.sum(P, axis=1) == 1):
        return False
    
    # Check if each column sums to 1
    if not np.all(np.sum(P, axis=0) == 1):
        return False
    
    return True


def compute_symmetry_score(A: np.ndarray, P: np.ndarray) -> float:
    """
    Compute the symmetry score of a graph A under permutation P.
    
    The symmetry score is defined as ||A - PAP^T||_F^2 / (n*(n-1)),
    where ||.||_F is the Frobenius norm.
    
    Args:
        A: Adjacency matrix of the graph
        P: Permutation matrix
        
    Returns:
        Symmetry score (lower is better)
    """
    n = A.shape[0]
    PAP = P @ A @ P.T
    symmetry_score = np.linalg.norm(A - PAP, ord='fro')**2 / (n * (n - 1))
    return symmetry_score
