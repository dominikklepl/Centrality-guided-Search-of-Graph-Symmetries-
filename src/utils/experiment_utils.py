"""Utility functions for running graph symmetry experiments."""

import hashlib
import os
import pickle
import csv
import numpy as np

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Where per-run permutations, pickles and timings are written. Overridable so a
# secondary experiment (e.g. the budget-matched runs, which use non-default
# step/restart counts) can be kept out of the published solutions/ tree instead
# of overwriting it.
SOLUTIONS_DIR = os.environ.get("SOLUTIONS_DIR", "solutions")

# Which tree of graph pickles the run scripts enumerate. The synthetic test set
# stays the default; the real-connectome case study points
# this at its own tree so the two never mix in one --all sweep:
#   SYM_TEST_DIR=data/real/graphs python run_basin.py --all --graph-type SC
TEST_DIR = os.environ.get("SYM_TEST_DIR", "data/test")

# Whether restart seeds are derived from (file, graph index, restart) rather than
# taken as `42 + graph_index + restart`. See restart_seed() below. Off by default
# so every synthetic result already on disk stays reproducible byte-for-byte.
DERIVED_SEEDS = os.environ.get("SYM_DERIVED_SEEDS", "") not in ("", "0")


def restart_seed(graph_file, graph_idx, restart, base):
    """The seed for one recorded restart of one graph.

    The historical scheme is ``base + restart`` with ``base = 42 + graph_idx``,
    which collides across graphs: restart *i* of graph *k* starts from the
    same initial permutation as restart *i-1* of graph *k+1*, so at R restarts
    two neighbouring graphs share R-1 of their R initialisations.

    On the synthetic test set that is harmless -- the graphs are different, and
    nothing downstream is a per-graph quantity. On a real cohort it is not: the
    graph index is a *subject*, the files are enumerated in a fixed order that
    blocks by site, and the per-subject quantities the analysis is built on
    (which nodes the search freezes, how the restarts spread) are then correlated
    between adjacent subjects for a reason that has nothing to do with their
    brains.

    With ``SYM_DERIVED_SEEDS=1`` the seed is BLAKE2b over the identifying tuple
    instead, so every (graph, restart) draws an independent stream and no two
    share one. ``hash()`` is salted per process and unusable for this. The graph
    *file* is part of the key, so the same subject at two densities is also
    independent.

    Off by default, deliberately: turning it on globally would silently make
    every run already in ``solutions_v2/`` irreproducible. Real-cohort runs set
    it explicitly.
    """
    if not DERIVED_SEEDS:
        return base + restart
    key = f"{os.path.basename(str(graph_file))}|{graph_idx}|{restart}"
    digest = hashlib.blake2b(key.encode(), digest_size=4).digest()
    return int.from_bytes(digest, "big")

# Which hyperparameter search a run script should load. The default, empty, is
# hyperparameters/{method}_hyperopt/, which holds the adopted
# configurations: tuned against the reported metric S', averaged one vote per
# graph. The V1 parameters that produced the published results are archived
# byte-identically in hyperparameters/superseded/{method}_hyperopt_v1/.
# A suffix selects a variant search instead:
#   SYM_PARAMS_SUFFIX=_pairs python run_annealing_centrality.py --all
PARAMS_SUFFIX = os.environ.get("SYM_PARAMS_SUFFIX", "")


def hyperparams_path(method):
    """Absolute path to the best_params.pkl a run script should use."""
    return os.path.join(
        PROJECT_ROOT, f"hyperparameters/{method}_hyperopt{PARAMS_SUFFIX}", "best_params.pkl"
    )


def get_all_test_files(specific_type=None):
    """Get all pickle files from the test directory.
    
    Args:
        specific_type: str, optional, specific graph type to filter by (e.g., 'BA', 'ER', 'LRM_ER_rewired')
        
    Returns:
        Dict mapping graph types to lists of file paths
    """
    test_dir = os.path.join(PROJECT_ROOT, TEST_DIR)
    
    subdirs = [d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))]
    if specific_type:
        if specific_type in subdirs:
            subdirs = [specific_type]
        else:
            print(f"Warning: Graph type '{specific_type}' not found in test directory")
            return {}
    
    all_files = {}
    for subdir in subdirs:
        all_files[subdir] = []
        subdir_path = os.path.join(test_dir, subdir)
        
        pickles = [f for f in os.listdir(subdir_path) 
                  if f.endswith('.p') and not f.endswith('_allInfo.p')]
        
        for pickle_file in pickles:
            all_files[subdir].append(os.path.join(subdir_path, pickle_file))
    
    return all_files

def add_shard_args(parser):
    """Give a runner the two flags `pbs/run_method.pbs` forwards.

    Every method takes them, so a method-targeted experiment can be fanned out
    over the chunk budget without touching the runner it needs.
    """
    parser.add_argument("--num-tasks", type=int, default=1,
                        help="Split the whole workload into this many shards (for PBS array jobs)")
    parser.add_argument("--task-index", type=int, default=0,
                        help="Which shard this process runs, 0-based (see --num-tasks)")
    return parser


def shard_cells(all_files, num_tasks=1, task_index=0):
    """The (graph_type, file) cells this shard owns, in a deterministic order.

    Sharding is by cell rather than by graph because
    `collect_results_for_file` writes the cell's `{algo}_time_{stem}.csv` from
    the graphs *this invocation* ran, and `collect_results.py` takes its rows
    from that timing file -- so two shards splitting one cell would each write a
    1/num_tasks timing file over the other's and the collected table would hold
    a fraction of the cell.

    Assignment is on the position in the sorted enumeration of *all* cells, not
    on the position among the outstanding ones, so a cell belongs to the same
    shard no matter how many graphs earlier jobs already finished.

    It is a position in *this* enumeration, so `--graph-type` (or a different
    `SYM_TEST_DIR`) redefines what shard k means. Fan out one method over one
    corpus at a time and the shards partition it exactly; mixing scopes under
    one method leaves cells unrun rather than double-run.
    """
    if num_tasks < 1:
        raise ValueError(f"--num-tasks must be >= 1, got {num_tasks}")
    if not 0 <= task_index < num_tasks:
        raise ValueError(f"--task-index must be in [0, {num_tasks}) for --num-tasks {num_tasks}")

    cells = [(graph_type, file)
             for graph_type, files in sorted(all_files.items())
             for file in sorted(files)]
    if num_tasks == 1:
        return cells

    mine = [cell for pos, cell in enumerate(cells) if pos % num_tasks == task_index]
    print(f"Shard {task_index}/{num_tasks} of {len(cells)} cells: {len(mine)} cells here")
    return mine


def is_already_processed(graph_file, graph_idx, graph_type, algorithm="random"):
    """Check if a graph has already been processed.
    
    Args:
        graph_file: str, path to the graph file
        graph_idx: int, index of the graph in the file
        graph_type: str, type of the graph (e.g., 'BA', 'ER', 'LRM_ER_rewired')
        algorithm: str, algorithm used for processing (default: "random")
        
    Returns:
        bool: True if the graph has already been processed
    """
    file_basename = os.path.basename(graph_file)
    
    # Extract filename info
    parts = file_basename.split('_')
    nodes_part = next(p for p in parts if p.startswith('nNodes'))
    density_part = next(p for p in parts if p.startswith('density'))
    
    if graph_type == 'LRM_ER_rewired':
        # Extract rewiring parameter for LRM graphs
        rew_part = next(p for p in parts if p.startswith('rew'))
        # Remove .p extension from rew_part if present
        rew_part = rew_part.rstrip('.p')
        base_name = f"{algorithm}_permutations_LRM_ER_{nodes_part}_{density_part}_{rew_part}_sim{graph_idx}"
    elif graph_type == 'MMM_swapped':
        # Must match `get_output_paths` exactly, or every graph looks unprocessed
        # and the runners redo the whole family on every invocation.
        pert_part = next(p for p in parts if p.startswith('pert')).rstrip('.p')
        base_name = f"{algorithm}_permutations_MMM_{nodes_part}_{density_part}_{pert_part}_sim{graph_idx}"
    else:
        # For non-LRM graphs
        density_part = density_part.rstrip('.p')  # Remove .p extension if present
        base_name = f"{algorithm}_permutations_{graph_type}_{nodes_part}_{density_part}_sim{graph_idx}"
    
    csv_file = os.path.join(SOLUTIONS_DIR, algorithm, graph_type, 'Permutations', f"{base_name}.csv")
    return os.path.exists(csv_file)

def _time_per_iteration(result):
    """Seconds per iteration, or "" when the runner did not report a budget.

    This division is the last step of a run that has already cost hours, and it
    used to be written inline. A runner that reports `n_iter=None` -- which the
    hybrid arms do whenever their budget is expressed as steps *spent* rather
    than a step cap -- then raised TypeError here, after every permutation had
    been computed and written but before the timing CSV and the combined pickle
    were. That is the worst possible place to fail: `is_already_processed()`
    keys on the permutation CSV, so the rerun skips every graph, collects an
    empty list and never rebuilds what was lost. One derived column is not worth
    that, so a missing budget blanks the column instead of killing the file.
    """
    n_iter = result.get('n_iter')
    if not n_iter:
        return ""
    return result['time'] / n_iter


def collect_results_for_file(file_results, algorithm="random"):
    """Collect results for all indices of the same file.
    
    Args:
        file_results: list of dictionaries with results
        algorithm: str, algorithm used for processing (default: "random")
    """
    if not file_results:
        return
    
    file_results.sort(key=lambda x: x['index'])
    
    graph_type = file_results[0]['graph_type']
    base_name = file_results[0]['base_name']
    file_path = file_results[0]['file']
    
    print(f"\nCollecting results for {file_path}")
    print(f"  Base name: {base_name}")
    print(f"  Number of graphs: {len(file_results)}")
    
    # Create a 3D array of permutations
    perm_length = len(file_results[0]['permutation'])
    num_graphs = len(file_results)
    all_permutations = np.zeros((num_graphs, perm_length, perm_length))
    
    # Create timing filename by extracting parts - strip any existing .p extension first
    timing_base_name = base_name.rstrip('.p').replace(f"{algorithm}_", f"{algorithm}_time_")
    timing_file = os.path.join(SOLUTIONS_DIR, algorithm, graph_type, f"{timing_base_name}.csv")
    
    os.makedirs(os.path.dirname(timing_file), exist_ok=True)
    
    with open(timing_file, 'w', newline='') as f:
        writer = csv.writer(f)
        # Check if we have min/median/max metrics (from multiple restarts)
        has_multiple_metrics = 'median_value' in file_results[0] and 'max_value' in file_results[0]
        
        if has_multiple_metrics:
            writer.writerow([
                'Graph_Index', 'Total_Time', 'Solution_Time', 'Time_Per_Iteration', 
                'Min_Value', 'Median_Value', 'Max_Value',
                'Iterations', 'Min_Fixed_Points', 'Median_Fixed_Points', 'Max_Fixed_Points', 'Restarts'
            ])
        else:
            writer.writerow(['Graph_Index', 'Total_Time', 'Solution_Time', 'Time_Per_Iteration', 'Value', 'Iterations', 'Fixed_Points'])
        
        for result in file_results:
            if has_multiple_metrics:
                writer.writerow([
                    result['index'],
                    result['total_time'],
                    result['time'],
                    _time_per_iteration(result),
                    result['value'],
                    result.get('median_value', 0),
                    result.get('max_value', 0),
                    result['n_iter'],
                    result.get('fixed_points', 0),
                    result.get('median_value_fixed_points', 0),
                    result.get('max_value_fixed_points', 0),
                    result.get('restarts', 1)
                ])
            else:
                writer.writerow([
                    result['index'],
                    result['total_time'],
                    result['time'],
                    _time_per_iteration(result),
                    result['value'],
                    result['n_iter'],
                    result.get('fixed_points', 0)  # Use get() to handle older results without fixed_points
                ])
    
    print(f"  Saved timing information to {timing_file}")
    
    # Fill in the permutations
    for i, result in enumerate(file_results):
        perm_matrix = np.zeros((perm_length, perm_length))
        for j, p in enumerate(result['permutation']):
            perm_matrix[j, int(p)] = 1
        all_permutations[i] = perm_matrix
    
    # Save to pickle without double .p extension
    clean_base_name = base_name.rstrip('.p')
    output_file = os.path.join(SOLUTIONS_DIR, algorithm, graph_type, f"{clean_base_name}.p")
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'wb') as f:
        pickle.dump(all_permutations, f)
    
    print(f"  Saved combined results to {output_file}")
    print(f"  Permutation array shape: {all_permutations.shape}")

def get_permutation_output_paths(graph_file, graph_idx, graph_type, algorithm="random", create_dirs=True):
    """Get output paths for saving permutation results.
    
    Args:
        graph_file: str, path to the graph file
        graph_idx: int, index of the graph in the file
        graph_type: str, type of the graph
        algorithm: str, algorithm used for processing (default: "random")
        create_dirs: bool, whether to create output directories (default: True)
        
    Returns:
        tuple: (output_dir, permutations_dir, base_name)
    """
    # Extract info from filename
    file_basename = os.path.basename(graph_file)
    
    # Prepare output directories
    output_dir = os.path.join(SOLUTIONS_DIR, algorithm, graph_type)
    permutations_dir = os.path.join(output_dir, 'Permutations')
    
    if create_dirs:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(permutations_dir, exist_ok=True)
    
    # Extract filename info for naming results
    parts = file_basename.split('_')
    nodes_part = next(p for p in parts if p.startswith('nNodes'))
    density_part = next(p for p in parts if p.startswith('density'))
    
    if graph_type == 'LRM_ER_rewired':
        # Extract rewiring parameter for LRM graphs
        rew_part = next(p for p in parts if p.startswith('rew'))
        # Remove .p extension from rew_part if present
        rew_part = rew_part.rstrip('.p')
        base_name = f"{algorithm}_permutations_LRM_ER_{nodes_part}_{density_part}_{rew_part}_sim{graph_idx}"
        pickle_base_name = f"{algorithm}_LRM_ER_{nodes_part}_{density_part}_{rew_part}"
    elif graph_type == 'MMM_swapped':
        # The MMM's difficulty axis is a swap count, so it has to reach the
        # solution filename the way the LRM's `rew` does -- without it, every
        # perturbation level of one (n, density) cell would write to the same
        # file and silently overwrite the others.
        pert_part = next(p for p in parts if p.startswith('pert')).rstrip('.p')
        base_name = f"{algorithm}_permutations_MMM_{nodes_part}_{density_part}_{pert_part}_sim{graph_idx}"
        pickle_base_name = f"{algorithm}_MMM_{nodes_part}_{density_part}_{pert_part}"
    else:
        # For non-LRM graphs
        density_part = density_part.rstrip('.p')  # Remove .p extension if present
        base_name = f"{algorithm}_permutations_{graph_type}_{nodes_part}_{density_part}_sim{graph_idx}"
        pickle_base_name = f"{algorithm}_{graph_type}_{nodes_part}_{density_part}"
    
    return output_dir, permutations_dir, base_name, pickle_base_name

def save_permutation_result(permutation, graph_file, graph_idx, graph_type, algorithm="random", 
                       all_permutations=None, all_values=None, all_fixed_points=None):
    """Save permutation results to CSV.
    
    Args:
        permutation: numpy array, the best permutation to save
        graph_file: str, path to the graph file
        graph_idx: int, index of the graph in the file
        graph_type: str, type of the graph
        algorithm: str, algorithm used for processing (default: "random")
        all_permutations: list of numpy arrays, all permutations from multiple runs (default: None)
        all_values: list of float, symmetry values for each permutation (default: None)
        all_fixed_points: list of int, fixed points for each permutation (default: None)
        
    Returns:
        str: path to the saved CSV file
    """
    _, permutations_dir, base_name, _ = get_permutation_output_paths(
        graph_file, graph_idx, graph_type, algorithm
    )
    
    # Remove any ".p" extension from the base_name to avoid filenames like "name.p.csv"
    clean_base_name = base_name.rstrip('.p')
    csv_file = os.path.join(permutations_dir, f"{clean_base_name}.csv")
    
    # If we have multiple permutations from different runs, save them all
    if all_permutations is not None and all_values is not None and all_fixed_points is not None:
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            # Write header row
            writer.writerow(['Run', 'Value', 'Fixed_Points'] + [f'Node_{i}' for i in range(len(permutation))])
            
            # Write each permutation with its statistics
            for i, (perm, value, fixed_points) in enumerate(zip(all_permutations, all_values, all_fixed_points)):
                writer.writerow([i, value, fixed_points] + list(perm))
    else:
        # Fall back to original behavior for single permutation
        with open(csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(permutation)
    
    return csv_file
