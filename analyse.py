#!/usr/bin/env python3
"""
Graph Symmetry Optimization Analysis

Python version of the R analysis script, using Seaborn object API
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set the theme and styles
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titleweight': 'bold',
    'axes.labelweight': 'bold',
    'axes.titlesize': 14,
    'xtick.color': 'black',
    'ytick.color': 'black'
})

# Create directories for figures
os.makedirs("figures/min", exist_ok=True)
os.makedirs("figures/max", exist_ok=True)
os.makedirs("figures/median", exist_ok=True)

# Method name mapping
method_name_mapping = {
    "basin": "BASIN",
    "annealing": "SA",
    "annealing_centrality": "SA-CG",
    "random": "Random",
    "aco": "ACO",
    "pso": "PSO",
    "qsa": "QSA",
    "genetic": "GA",
    "ga_cg": "GA-CG",
    "pso_centrality": "PSO-CG",
    "aco_centrality": "ACO-CG"
}

def get_nice_method_name(method):
    """Get the nice method name from the mapping"""
    return method_name_mapping.get(method, method)

# Load data
def load_and_preprocess_data():
    """Load and preprocess the data"""
    results = pd.read_csv("results/combined_results.csv")
    
    # Select and rename columns
    results = results.drop(columns=['Solution_Time', 'Time_Per_Iteration', 'Iterations', 'source_file'])
    
    # Apply method name mapping
    results['optimization_method'] = results['optimization_method'].apply(get_nice_method_name)
    
    # Create size_density column
    results['size_density'] = results['size'].astype(str) + " nodes, density " + results['density'].astype(str)
    
    # Rename columns
    results = results.rename(columns={
        'optimization_method': 'method',
        'Min_Value': 'S_min',
        'Median_Value': 'S_median',
        'Max_Value': 'S_max',
        'Min_Fixed_Points': 'FP_min',
        'Median_Fixed_Points': 'FP_median',
        'Max_Fixed_Points': 'FP_max',
        'graph_type': 'type'
    })
    
    # Filter methods to keep only specific ones
    methods_to_keep = ["Random", "SA", "SA-CG", "QSA", "BASIN", "GA-CG"]
    results = results[results['method'].isin(methods_to_keep)]
    
    return results

# Function to compute symmetry score
def compute_symmetry_score(S_value, fixed_points, n):
    """Compute the symmetry score with fixed points penalty"""
    S_raw = S_value * (n * (n - 1))
    denominator = (n * (n - 1)) - 2 * fixed_points * (fixed_points - 1)
    return S_raw / denominator

# Re-normalize the S value and penalize fixed points
def normalize_scores(results):
    """Normalize scores and add penalties for fixed points"""
    # Convert size to numeric
    results['size'] = pd.to_numeric(results['size'])
    
    # Group by type, size, density, Graph_Index
    grouped = results.groupby(['type', 'size', 'density', 'Graph_Index'])
    
    # Initialize new columns
    results['Score_min'] = 0.0
    results['Score_median'] = 0.0
    results['Score_max'] = 0.0
    
    # Process each group
    for (type_val, size_val, density_val, graph_idx), group in grouped:
        # Compute scores
        score_min = group.apply(
            lambda row: compute_symmetry_score(row['S_min'], row['FP_min'], size_val),
            axis=1
        )
        score_median = group.apply(
            lambda row: compute_symmetry_score(row['S_median'], row['FP_median'], size_val),
            axis=1
        )
        score_max = group.apply(
            lambda row: compute_symmetry_score(row['S_max'], row['FP_max'], size_val),
            axis=1
        )
        
        # Normalize by max value in group
        max_score_min = score_min.max()
        max_score_median = score_median.max()
        max_score_max = score_max.max()
        
        # Avoid division by zero
        if max_score_min > 0:
            score_min = score_min / max_score_min
        if max_score_median > 0:
            score_median = score_median / max_score_median
        if max_score_max > 0:
            score_max = score_max / max_score_max
            
        # Update results
        results.loc[score_min.index, 'Score_min'] = score_min.values
        results.loc[score_median.index, 'Score_median'] = score_median.values
        results.loc[score_max.index, 'Score_max'] = score_max.values
    
    # Remove Graph_Index and filter out Random method
    results = results.drop(columns=['Graph_Index'])
    results = results[results['method'] != "Random"]
    
    return results

# Plot boxplots for different graph types
def plot_boxplots(results, graph_type, measures=['min', 'max', 'median']):
    """Plot boxplots for specified graph type"""
    # Filter results for the specified graph type
    type_results = results[results['type'] == graph_type].copy()
    
    if len(type_results) == 0:
        print(f"No data for graph type: {graph_type}")
        return
    
    for measure in measures:
        # Setup figure based on graph type
        if graph_type == 'LRM_ER_rewired':
            fig, axes = plt.subplots(len(type_results['size'].unique()), 
                                     len(type_results['density'].unique()), 
                                     figsize=(12, 10))
            if len(type_results['size'].unique()) == 1 or len(type_results['density'].unique()) == 1:
                axes = np.array([axes])
        else:
            fig, axes = plt.subplots(1, len(type_results['size'].unique()), figsize=(14, 6))
            if len(type_results['size'].unique()) == 1:
                axes = np.array([axes])
        
        # Handle LRM_ER_rewired type (has rewired parameter)
        if graph_type == 'LRM_ER_rewired':
            # Create a grid plot with size as rows and density as columns
            for i, size in enumerate(sorted(type_results['size'].unique())):
                for j, density in enumerate(sorted(type_results['density'].unique())):
                    size_density_data = type_results[
                        (type_results['size'] == size) & 
                        (type_results['density'] == density)
                    ]
                    
                    # Get the right axis
                    if len(type_results['size'].unique()) > 1 and len(type_results['density'].unique()) > 1:
                        ax = axes[i, j]
                    else:
                        idx = i if len(type_results['size'].unique()) > 1 else j
                        ax = axes[idx]
                    
                    # Create boxplot
                    sns.boxplot(
                        data=size_density_data,
                        x='rewired',
                        y=f'Score_{measure}',
                        hue='method',
                        ax=ax,
                        palette='tab10'
                    )
                    
                    # Set titles and labels
                    ax.set_title(f'Size: {size}, Density: {density}')
                    ax.set_xlabel('Rewiring')
                    ax.set_ylabel(f'Normalised Score ({measure})')
                    
                    # Only show legend in first plot
                    if i > 0 or j > 0:
                        ax.get_legend().remove()
            
            # Overall title
            fig.suptitle(f'LRM Graphs - {measure.capitalize()} Score', fontsize=16, y=1.02)
            plt.tight_layout()
            plt.savefig(f'figures/{measure}/normalised_{graph_type}_boxplot.png', dpi=300, bbox_inches='tight')
            
            # Same for S-value
            fig, axes = plt.subplots(len(type_results['size'].unique()), 
                                     len(type_results['density'].unique()), 
                                     figsize=(12, 10))
            if len(type_results['size'].unique()) == 1 or len(type_results['density'].unique()) == 1:
                axes = np.array([axes])
            
            for i, size in enumerate(sorted(type_results['size'].unique())):
                for j, density in enumerate(sorted(type_results['density'].unique())):
                    size_density_data = type_results[
                        (type_results['size'] == size) & 
                        (type_results['density'] == density)
                    ]
                    
                    # Get the right axis
                    if len(type_results['size'].unique()) > 1 and len(type_results['density'].unique()) > 1:
                        ax = axes[i, j]
                    else:
                        idx = i if len(type_results['size'].unique()) > 1 else j
                        ax = axes[idx]
                    
                    # Create boxplot
                    sns.boxplot(
                        data=size_density_data,
                        x='rewired',
                        y=f'S_{measure}',
                        hue='method',
                        ax=ax,
                        palette='tab10'
                    )
                    
                    # Set titles and labels
                    ax.set_title(f'Size: {size}, Density: {density}')
                    ax.set_xlabel('Rewiring')
                    ax.set_ylabel(f'S(A,P) ({measure})')
                    
                    # Only show legend in first plot
                    if i > 0 or j > 0:
                        ax.get_legend().remove()
            
            # Overall title
            fig.suptitle(f'LRM Graphs - {measure.capitalize()} S-value', fontsize=16, y=1.02)
            plt.tight_layout()
            plt.savefig(f'figures/{measure}/Svalue_{graph_type}_boxplot.png', dpi=300, bbox_inches='tight')
            
        else:
            # For BA and ER graphs (no rewired parameter)
            for i, size in enumerate(sorted(type_results['size'].unique())):
                size_data = type_results[type_results['size'] == size]
                
                # Create boxplot for normalized score
                sns.boxplot(
                    data=size_data,
                    x='density',
                    y=f'Score_{measure}',
                    hue='method',
                    ax=axes[i],
                    palette='tab10'
                )
                
                # Set titles and labels
                axes[i].set_title(f'Size: {size}')
                axes[i].set_xlabel('Density')
                axes[i].set_ylabel(f'Normalised Score ({measure})')
                
                # Only show legend in first plot
                if i > 0:
                    axes[i].get_legend().remove()
            
            # Overall title
            graph_type_name = "Erdos-Renyi" if graph_type == "ER" else "Barabasi-Albert"
            fig.suptitle(f'{graph_type_name} Graphs - {measure.capitalize()} Score', fontsize=16, y=1.02)
            plt.tight_layout()
            plt.savefig(f'figures/{measure}/normalised_{graph_type}_boxplot.png', dpi=300, bbox_inches='tight')
            
            # Create a new figure for S-value
            fig, axes = plt.subplots(1, len(type_results['size'].unique()), figsize=(14, 6))
            if len(type_results['size'].unique()) == 1:
                axes = np.array([axes])
            
            for i, size in enumerate(sorted(type_results['size'].unique())):
                size_data = type_results[type_results['size'] == size]
                
                # Create boxplot for S-value
                sns.boxplot(
                    data=size_data,
                    x='density',
                    y=f'S_{measure}',
                    hue='method',
                    ax=axes[i],
                    palette='tab10'
                )
                
                # Set titles and labels
                axes[i].set_title(f'Size: {size}')
                axes[i].set_xlabel('Density')
                axes[i].set_ylabel(f'S(A,P) ({measure})')
                
                # Only show legend in first plot
                if i > 0:
                    axes[i].get_legend().remove()
            
            # Overall title
            fig.suptitle(f'{graph_type_name} Graphs - {measure.capitalize()} S-value', fontsize=16, y=1.02)
            plt.tight_layout()
            plt.savefig(f'figures/{measure}/Svalue_{graph_type}_boxplot.png', dpi=300, bbox_inches='tight')
        
        plt.close('all')

# Plot violin plots
def plot_violins(results, graph_type, measures=['min', 'max', 'median']):
    """Plot violin plots for specified graph type"""
    # Same as boxplots but with violin plots
    # Filter results for the specified graph type
    type_results = results[results['type'] == graph_type].copy()
    
    if len(type_results) == 0:
        print(f"No data for graph type: {graph_type}")
        return
    
    for measure in measures:
        # Setup figure based on graph type
        if graph_type == 'LRM_ER_rewired':
            fig, axes = plt.subplots(len(type_results['size'].unique()), 
                                     len(type_results['density'].unique()), 
                                     figsize=(12, 10))
            if len(type_results['size'].unique()) == 1 or len(type_results['density'].unique()) == 1:
                axes = np.array([axes])
        else:
            fig, axes = plt.subplots(1, len(type_results['size'].unique()), figsize=(14, 6))
            if len(type_results['size'].unique()) == 1:
                axes = np.array([axes])
        
        # Handle LRM_ER_rewired type (has rewired parameter)
        if graph_type == 'LRM_ER_rewired':
            # Create a grid plot with size as rows and density as columns
            for i, size in enumerate(sorted(type_results['size'].unique())):
                for j, density in enumerate(sorted(type_results['density'].unique())):
                    size_density_data = type_results[
                        (type_results['size'] == size) & 
                        (type_results['density'] == density)
                    ]
                    
                    # Get the right axis
                    if len(type_results['size'].unique()) > 1 and len(type_results['density'].unique()) > 1:
                        ax = axes[i, j]
                    else:
                        idx = i if len(type_results['size'].unique()) > 1 else j
                        ax = axes[idx]
                    
                    # Create violin plot
                    sns.violinplot(
                        data=size_density_data,
                        x='rewired',
                        y=f'Score_{measure}',
                        hue='method',
                        ax=ax,
                        palette='tab10',
                        inner='quartile',
                        cut=0
                    )
                    
                    # Set titles and labels
                    ax.set_title(f'Size: {size}, Density: {density}')
                    ax.set_xlabel('Rewiring')
                    ax.set_ylabel(f'Normalised Score ({measure})')
                    
                    # Only show legend in first plot
                    if i > 0 or j > 0:
                        ax.get_legend().remove()
            
            # Overall title
            fig.suptitle(f'LRM Graphs - {measure.capitalize()} Score', fontsize=16, y=1.02)
            plt.tight_layout()
            plt.savefig(f'figures/{measure}/normalised_{graph_type}_violin.png', dpi=300, bbox_inches='tight')
            
            # Same for S-value
            fig, axes = plt.subplots(len(type_results['size'].unique()), 
                                     len(type_results['density'].unique()), 
                                     figsize=(12, 10))
            if len(type_results['size'].unique()) == 1 or len(type_results['density'].unique()) == 1:
                axes = np.array([axes])
            
            for i, size in enumerate(sorted(type_results['size'].unique())):
                for j, density in enumerate(sorted(type_results['density'].unique())):
                    size_density_data = type_results[
                        (type_results['size'] == size) & 
                        (type_results['density'] == density)
                    ]
                    
                    # Get the right axis
                    if len(type_results['size'].unique()) > 1 and len(type_results['density'].unique()) > 1:
                        ax = axes[i, j]
                    else:
                        idx = i if len(type_results['size'].unique()) > 1 else j
                        ax = axes[idx]
                    
                    # Create violin plot
                    sns.violinplot(
                        data=size_density_data,
                        x='rewired',
                        y=f'S_{measure}',
                        hue='method',
                        ax=ax,
                        palette='tab10',
                        inner='quartile',
                        cut=0
                    )
                    
                    # Set titles and labels
                    ax.set_title(f'Size: {size}, Density: {density}')
                    ax.set_xlabel('Rewiring')
                    ax.set_ylabel(f'S(A,P) ({measure})')
                    
                    # Only show legend in first plot
                    if i > 0 or j > 0:
                        ax.get_legend().remove()
            
            # Overall title
            fig.suptitle(f'LRM Graphs - {measure.capitalize()} S-value', fontsize=16, y=1.02)
            plt.tight_layout()
            plt.savefig(f'figures/{measure}/Svalue_{graph_type}_violin.png', dpi=300, bbox_inches='tight')
            
        else:
            # For BA and ER graphs (no rewired parameter)
            for i, size in enumerate(sorted(type_results['size'].unique())):
                size_data = type_results[type_results['size'] == size]
                
                # Create violin plot for normalized score
                sns.violinplot(
                    data=size_data,
                    x='density',
                    y=f'Score_{measure}',
                    hue='method',
                    ax=axes[i],
                    palette='tab10',
                    inner='quartile',
                    cut=0
                )
                
                # Set titles and labels
                axes[i].set_title(f'Size: {size}')
                axes[i].set_xlabel('Density')
                axes[i].set_ylabel(f'Normalised Score ({measure})')
                
                # Only show legend in first plot
                if i > 0:
                    axes[i].get_legend().remove()
            
            # Overall title
            graph_type_name = "Erdos-Renyi" if graph_type == "ER" else "Barabasi-Albert"
            fig.suptitle(f'{graph_type_name} Graphs - {measure.capitalize()} Score', fontsize=16, y=1.02)
            plt.tight_layout()
            plt.savefig(f'figures/{measure}/normalised_{graph_type}_violin.png', dpi=300, bbox_inches='tight')
            
            # Create a new figure for S-value
            fig, axes = plt.subplots(1, len(type_results['size'].unique()), figsize=(14, 6))
            if len(type_results['size'].unique()) == 1:
                axes = np.array([axes])
            
            for i, size in enumerate(sorted(type_results['size'].unique())):
                size_data = type_results[type_results['size'] == size]
                
                # Create violin plot for S-value
                sns.violinplot(
                    data=size_data,
                    x='density',
                    y=f'S_{measure}',
                    hue='method',
                    ax=axes[i],
                    palette='tab10',
                    inner='quartile',
                    cut=0
                )
                
                # Set titles and labels
                axes[i].set_title(f'Size: {size}')
                axes[i].set_xlabel('Density')
                axes[i].set_ylabel(f'S(A,P) ({measure})')
                
                # Only show legend in first plot
                if i > 0:
                    axes[i].get_legend().remove()
            
            # Overall title
            fig.suptitle(f'{graph_type_name} Graphs - {measure.capitalize()} S-value', fontsize=16, y=1.02)
            plt.tight_layout()
            plt.savefig(f'figures/{measure}/Svalue_{graph_type}_violin.png', dpi=300, bbox_inches='tight')
        
        plt.close('all')

# Plot fixed points vs S-value for LRM_ER_rewired graphs
def plot_fp_vs_s(results):
    """Plot fixed points vs S-value for LRM_ER_rewired graphs"""
    # Filter data
    lrm_data = results[
        (results['type'] == 'LRM_ER_rewired') & 
        (results['rewired'] > 0) & 
        (results['method'] != 'Random')
    ].copy()
    
    if len(lrm_data) == 0:
        print("No data for LRM_ER_rewired with rewired > 0")
        return
    
    # Normalize fixed points by size
    lrm_data['FP_min'] = lrm_data['FP_min'] / lrm_data['size']
    lrm_data['density'] = lrm_data['density'].astype(str)
    
    # Setup figure
    fig, axes = plt.subplots(
        len(lrm_data['size'].unique()),
        len(lrm_data['rewired'].unique()),
        figsize=(15, 10)
    )
    
    # Single axis case
    if len(lrm_data['size'].unique()) == 1 and len(lrm_data['rewired'].unique()) == 1:
        axes = np.array([[axes]])
    # One row or one column
    elif len(lrm_data['size'].unique()) == 1 or len(lrm_data['rewired'].unique()) == 1:
        axes = axes.reshape(-1, 1) if len(lrm_data['size'].unique()) > 1 else axes.reshape(1, -1)
    
    # Plot each subgroup
    for i, size in enumerate(sorted(lrm_data['size'].unique())):
        for j, rewired in enumerate(sorted(lrm_data['rewired'].unique())):
            subset = lrm_data[(lrm_data['size'] == size) & (lrm_data['rewired'] == rewired)]
            
            # Create scatter plot
            ax = axes[i, j]
            sns.scatterplot(
                data=subset,
                x='S_min',
                y='FP_min',
                hue='method',
                style='density',
                ax=ax
            )
            
            # Set titles and labels
            ax.set_title(f'Size: {size}, Rewired: {rewired}')
            ax.set_xlabel('S(A,P) min')
            ax.set_ylabel('Fixed Points / Size')
            
            # Only show legend in first plot
            if i > 0 or j > 0:
                ax.get_legend().remove()
    
    # Overall title
    fig.suptitle('Fixed Points vs S-value for LRM Graphs', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig('figures/fixed_points_vs_s_value.png', dpi=300, bbox_inches='tight')
    plt.close()

# Plot stability across runs
def plot_stability(results):
    """Plot stability across runs for different methods"""
    # Compute stability measures
    stability = results.copy()
    stability['S_stability'] = abs(stability['S_max'] - stability['S_median'])
    stability['stability'] = abs(stability['Score_max'] - stability['Score_median'])
    
    # Setup figure
    fig, axes = plt.subplots(
        len(stability['density'].unique()),
        len(stability['type'].unique()),
        figsize=(15, 8)
    )
    
    # Single axis case
    if len(stability['density'].unique()) == 1 and len(stability['type'].unique()) == 1:
        axes = np.array([[axes]])
    # One row or one column
    elif len(stability['density'].unique()) == 1 or len(stability['type'].unique()) == 1:
        axes = axes.reshape(-1, 1) if len(stability['density'].unique()) > 1 else axes.reshape(1, -1)
    
    # Plot each subgroup
    for i, density in enumerate(sorted(stability['density'].unique())):
        for j, graph_type in enumerate(sorted(stability['type'].unique())):
            subset = stability[(stability['density'] == density) & (stability['type'] == graph_type)]
            
            # Create violin plot
            ax = axes[i, j]
            sns.violinplot(
                data=subset,
                x='method',
                y='S_stability',
                ax=ax,
                palette='tab10',
                inner='quartile',
                cut=0
            )
            
            # Set titles and labels
            ax.set_title(f'Type: {graph_type}, Density: {density}')
            ax.set_xlabel(None)
            ax.set_ylabel('S(A,P)_max - S(A,P)_min')
            
            # Rotate x labels
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    
    # Overall title
    fig.suptitle('Optimizer Stability', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig('figures/stability.png', dpi=300, bbox_inches='tight')
    plt.close()

# Plot execution time
def plot_execution_time(results):
    """Plot execution time for different methods"""
    # Filter for LRM_ER_rewired graphs
    lrm_data = results[results['type'] == 'LRM_ER_rewired'].copy()
    
    if len(lrm_data) == 0:
        print("No data for LRM_ER_rewired")
        return
    
    # Normalize execution time by number of restarts
    lrm_data['Total_Time'] = lrm_data['Total_Time'] / lrm_data['Restarts']
    
    # Setup figure
    fig, axes = plt.subplots(
        len(lrm_data['size'].unique()),
        len(lrm_data['rewired'].unique()),
        figsize=(15, 10)
    )
    
    # Single axis case
    if len(lrm_data['size'].unique()) == 1 and len(lrm_data['rewired'].unique()) == 1:
        axes = np.array([[axes]])
    # One row or one column
    elif len(lrm_data['size'].unique()) == 1 or len(lrm_data['rewired'].unique()) == 1:
        axes = axes.reshape(-1, 1) if len(lrm_data['size'].unique()) > 1 else axes.reshape(1, -1)
    
    # Plot each subgroup
    for i, size in enumerate(sorted(lrm_data['size'].unique())):
        for j, rewired in enumerate(sorted(lrm_data['rewired'].unique())):
            subset = lrm_data[(lrm_data['size'] == size) & (lrm_data['rewired'] == rewired)]
            
            # Create boxplot
            ax = axes[i, j]
            sns.boxplot(
                data=subset,
                x='method',
                y='Total_Time',
                ax=ax,
                palette='tab10'
            )
            
            # Set log scale
            ax.set_yscale('log')
            
            # Set titles and labels
            ax.set_title(f'Size: {size}, Rewired: {rewired}')
            ax.set_xlabel(None)
            ax.set_ylabel('Average Execution Time (log(s))')
            
            # Rotate x labels
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    
    # Overall title
    fig.suptitle('Execution Time', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig('figures/execution_times.png', dpi=300, bbox_inches='tight')
    plt.close()

# Main function
def main():
    """Main function to run the analysis"""
    # Load and preprocess data
    results = load_and_preprocess_data()
    
    # Normalize scores
    results = normalize_scores(results)
    
    # Plot boxplots for each graph type
    measures = ['min', 'max', 'median']
    for graph_type in ['ER', 'BA', 'LRM_ER_rewired']:
        plot_boxplots(results, graph_type, measures)
        plot_violins(results, graph_type, measures)
    
    # Plot fixed points vs S-value
    plot_fp_vs_s(results)
    
    # Plot stability
    plot_stability(results)
    
    # Plot execution time
    plot_execution_time(results)

if __name__ == "__main__":
    main()
