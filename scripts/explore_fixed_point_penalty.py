import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
from src.grass.opt import GRASS, multi_restart  # noqa: E402

# Configuration
SEED = 42
PENALTY_WEIGHTS = np.linspace(0.5, 10, 50)
NUM_RESTARTS = 3


def get_all_files(dir="data/training/", specific_type=None, node_size=None):
    """Get pickle files from the specified directory.

    Args:
        dir: Directory to search for data files
        specific_type: Optional string to filter only specific graph types (BA, ER, LRM_ER_rewired)
        node_size: Optional integer to filter only graphs with a specific node size (20, 50, 100)
    """
    test_dir = os.path.join(PROJECT_ROOT, dir)

    # Get all subdirectories
    subdirs = [
        d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))
    ]
    if specific_type:
        if specific_type in subdirs:
            subdirs = [specific_type]
        else:
            print(f"Warning: Graph type '{specific_type}' not found in test directory")
            return []

    all_files = []
    for subdir in subdirs:
        subdir_path = os.path.join(test_dir, subdir)

        # Get all pickle files that don't end with _allInfo.p
        pickles = [
            f
            for f in os.listdir(subdir_path)
            if f.endswith(".p") and not f.endswith("_allInfo.p")
        ]

        for pickle_file in pickles:
            # Filter by node size if specified
            if node_size is not None:
                size_str = f"nNodes{node_size}"
                if size_str not in pickle_file:
                    continue

            all_files.append(os.path.join(subdir_path, pickle_file))

    return all_files


def run_one_graph(A, optimiser, fixed_point_penalty_weight):
    """Run GRASS optimization on a single graph adjacency matrix."""
    # Update the fixed point penalty weight
    optimiser.fixed_point_penalty_weight = fixed_point_penalty_weight
    optimiser.reset(A)
    
    # Run multi-restart optimization
    P, S_value, _ = multi_restart(
        optimizer=optimiser, num_restarts=NUM_RESTARTS, seed=SEED, verbose=False
    )

    n = A.shape[0]  # Number of nodes
    FP = np.sum(np.diag(P))
    A_P = P @ A @ P.T
    norm = np.linalg.norm(A - A_P, ord="fro") ** 2
    
    S_denominator = n * (n - 1)
    SFP_denominator = (n * (n - 1)) - (2*FP*(FP-1))
    
    S_value = norm / S_denominator
    
    # Avoid division by zero
    if SFP_denominator <= 0:
        normalized_S = 1.0
    else:
        normalized_S = norm / SFP_denominator
    
    return S_value, FP, normalized_S


def main():
    # Load best parameters from hyperopt_grass
    best_params_path = os.path.join(PROJECT_ROOT, "hyperparameters", "grass_hyperopt", "best_params.pkl")
    with open(best_params_path, "rb") as f:
        params = pickle.load(f)
    
    # Create output directory
    output_dir = os.path.join(PROJECT_ROOT, "hyperparameters", "fixed_point_exploration")
    os.makedirs(output_dir, exist_ok=True)
    
    # Print the experiment configuration
    print("==== Starting Fixed Point Penalty Weight Exploration ====")
    print("Using best parameters from previous hyperopt as baseline")
    print(f"Testing {len(PENALTY_WEIGHTS)} different fixed_point_penalty_weight values")
    
    m_param = params.get("m_float", 10) if params.get("m_is_ratio", True) else int(params.get("m_int", 10))
    gamma = params.get("gamma", 0.1) if params.get("constrain_dstoch", True) else 0.0
    lambda_l2 = params.get("lambda_l2", 0.01) if params.get("constrain_l2", True) else 0.0
    lambda_ortho = params.get("lambda_ortho", 0.01) if params.get("constrain_ortho", True) else 0.0
    scheduler_factor = params.get("scheduler_factor", 0.1) if params.get("use_scheduler", True) else None
        
    config = {
        "m": m_param,
        "gamma": gamma,
        "learning_rate": params.get("learning_rate", 0.01),
        "fixed_point_penalty_weight": params.get("fixed_point_penalty_weight", 100.0),
        "beta": params.get("beta", 0.1),
        "eval_mode": params.get("eval_mode", "hungarian"),
        "lambda_l2": lambda_l2,
        "lambda_ortho": lambda_ortho,
        "scheduler_factor": scheduler_factor,
        "scheduler_patience": params.get("scheduler_patience", 10) if params.get("use_scheduler", True) else 100,
        "init_method": params.get("init_method", "random"),
    }
    
    # Initialize the GRASS optimizer with best parameters (except fixed_point_penalty_weight)
    optimiser = GRASS(
        A=np.zeros((10, 10)),  # Dummy initialization
        use_GPU=True,
        max_iter=1000,
        **config
    )
    
    # Get files for testing
    files = get_all_files(dir="data/test/")
    print(f"Testing on {len(files)} files")
    
    # Initialize results container
    results = {
        'penalty_weight': [],
        'graph_type': [],
        'graph_id': [],
        'S_value': [],
        'fixed_points': [],
        'normalized_S': [],
        'n_nodes': []
    }
    
    # Iterate through all penalty weights and graph files
    for penalty_weight in tqdm(PENALTY_WEIGHTS, desc="Testing penalty weights"):
        for f in files:
            # Extract graph type from file path
            graph_type = f.split('/')[-2]
            
            with open(f, "rb") as file:
                data = pickle.load(file)
                
            for graph_id, A in data.items():
                n_nodes = A.shape[0]
                S_value, fixed_points, normalized_S = run_one_graph(A, optimiser, penalty_weight)
                
                # Store results
                results['penalty_weight'].append(penalty_weight)
                results['graph_type'].append(graph_type)
                results['graph_id'].append(graph_id)
                results['S_value'].append(S_value)
                results['fixed_points'].append(fixed_points)
                results['normalized_S'].append(normalized_S)
                results['n_nodes'].append(n_nodes)
                
                # print(f"Penalty: {penalty_weight}, Graph: {graph_type}/{graph_id}, " 
                #       f"Nodes: {n_nodes}, Fixed points: {fixed_points}, "
                #       f"S_value: {S_value:.4f}, Normalized S: {normalized_S:.4f}")
    
    # Convert results to numpy arrays for easier analysis
    for key in results:
        results[key] = np.array(results[key])
    
    # Save raw results
    results_path = os.path.join(output_dir, "fixed_point_results.pkl")
    with open(results_path, "wb") as f:
        pickle.dump(results, f)
    print(f"Results saved to '{results_path}'")
    
    # Analyze and visualize results
    analyze_results(results, output_dir)


def analyze_results(results, output_dir):
    """Analyze and visualize the results."""
    # Create plots directory
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # Group results by graph type
    graph_types = np.unique(results['graph_type'])
    
    # Plot 1: Average normalized S-value vs penalty weight for each graph type
    plt.figure(figsize=(12, 8))
    for graph_type in graph_types:
        mask = results['graph_type'] == graph_type
        # Group by penalty weight and calculate mean
        unique_weights = np.unique(results['penalty_weight'][mask])
        norm_S_means = [np.mean(results['normalized_S'][mask & (results['penalty_weight'] == w)]) 
                        for w in unique_weights]
        plt.plot(unique_weights, norm_S_means, 'o-', label=f"{graph_type}")
    
    plt.xscale('log')
    plt.xlabel('Fixed Point Penalty Weight')
    plt.ylabel('Average Normalized S-value')
    plt.title('Effect of Fixed Point Penalty Weight on Normalized S-value')
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "normalized_S_vs_penalty.png"))
    
    # Plot 2: Average number of fixed points vs penalty weight for each graph type
    plt.figure(figsize=(12, 8))
    for graph_type in graph_types:
        mask = results['graph_type'] == graph_type
        # Group by penalty weight and calculate mean
        unique_weights = np.unique(results['penalty_weight'][mask])
        fp_means = [np.mean(results['fixed_points'][mask & (results['penalty_weight'] == w)]) 
                   for w in unique_weights]
        # Also calculate the average number of nodes for this graph type
        avg_nodes = np.mean(results['n_nodes'][mask])
        # Plot percentage of fixed points
        plt.plot(unique_weights, [fp/avg_nodes*100 for fp in fp_means], 'o-', 
                 label=f"{graph_type} (avg nodes: {avg_nodes:.1f})")
    
    plt.xscale('log')
    plt.xlabel('Fixed Point Penalty Weight')
    plt.ylabel('Average % of Nodes as Fixed Points')
    plt.title('Effect of Fixed Point Penalty Weight on Fixed Points')
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "fixed_points_vs_penalty.png"))
    
    # Plot 3: Tradeoff between normalized S-value and fixed points
    plt.figure(figsize=(12, 8))
    for graph_type in graph_types:
        mask = results['graph_type'] == graph_type
        # Group by penalty weight 
        unique_weights = np.unique(results['penalty_weight'][mask])
        norm_S_means = [np.mean(results['normalized_S'][mask & (results['penalty_weight'] == w)]) 
                        for w in unique_weights]
        avg_nodes = np.mean(results['n_nodes'][mask])
        fp_means = [np.mean(results['fixed_points'][mask & (results['penalty_weight'] == w)])/avg_nodes*100 
                   for w in unique_weights]
        
        # Add labels for each point showing the penalty weight
        for i, (x, y, w) in enumerate(zip(fp_means, norm_S_means, unique_weights)):
            plt.annotate(f"{w:.3f}", (x, y), textcoords="offset points", 
                        xytext=(0,10), ha='center')
            
        plt.plot(fp_means, norm_S_means, 'o-', label=f"{graph_type}")
    
    plt.xlabel('% of Nodes as Fixed Points')
    plt.ylabel('Average Normalized S-value')
    plt.title('Tradeoff Between Fixed Points and Normalized S-value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "normalized_S_vs_fixed_points.png"))
    
    print(f"Analysis plots saved to '{plots_dir}'")
    
    # Find optimal penalty weight based on normalized S-value
    optimal_weights = {}
    for graph_type in graph_types:
        mask = results['graph_type'] == graph_type
        # Group by penalty weight and calculate mean normalized S
        unique_weights = np.unique(results['penalty_weight'][mask])
        norm_S_means = [np.mean(results['normalized_S'][mask & (results['penalty_weight'] == w)]) 
                        for w in unique_weights]
        
        # Find index of minimum normalized S-value
        best_idx = np.argmin(norm_S_means)
        optimal_weights[graph_type] = {
            'optimal_penalty_weight': unique_weights[best_idx],
            'min_normalized_S': norm_S_means[best_idx],
            'avg_fixed_points_percent': np.mean(results['fixed_points'][mask & 
                                             (results['penalty_weight'] == unique_weights[best_idx])]) / 
                                    np.mean(results['n_nodes'][mask]) * 100
        }
    
    # Save optimal weights to a readable file
    summary_path = os.path.join(output_dir, "optimal_penalty_weights.txt")
    with open(summary_path, "w") as f:
        f.write("# Optimal Fixed Point Penalty Weights\n\n")
        f.write("Based on minimizing normalized S-value: S_value / (n(n-1) - (2*FP*(FP-1)))\n\n")
        
        for graph_type, data in optimal_weights.items():
            f.write(f"## {graph_type} graphs\n")
            f.write(f"- Optimal penalty weight: {data['optimal_penalty_weight']:.4f}\n")
            f.write(f"- Minimum normalized S-value: {data['min_normalized_S']:.4f}\n")
            f.write(f"- Average % of fixed points: {data['avg_fixed_points_percent']:.2f}%\n\n")
            
        # Calculate overall optimal weight (average across graph types)
        overall_optimal = np.mean([data['optimal_penalty_weight'] for data in optimal_weights.values()])
        f.write("## Overall recommendation\n")
        f.write(f"- Recommended fixed_point_penalty_weight: {overall_optimal:.4f}\n")
        f.write("\nThis value balances between allowing fixed points and finding global symmetries.\n")
    
    print(f"Optimal penalty weights summary saved to '{summary_path}'")


if __name__ == "__main__":
    main()
