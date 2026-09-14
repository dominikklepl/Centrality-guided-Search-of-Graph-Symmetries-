#!/usr/bin/env python3

import os
import sys
import pickle
import numpy as np
import time
import argparse
import multiprocessing
import traceback

# Add project root to path for importing from src
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(PROJECT_ROOT)

# Import utility functions
from src.utils.experiment_utils import (  # noqa: E402
    add_shard_args,
    restart_seed,
    shard_cells,
    hyperparams_path,
    get_all_test_files,
    is_already_processed,
    collect_results_for_file,
    save_permutation_result,
    get_permutation_output_paths
)


from src.annealing.sa_eigenvector_two_step import annealing  # noqa: E402
from src.annealing.hybrid import DEFAULT_ARMS as SA_DEFAULT_ARMS  # noqa: E402
from src.annealing.hybrid import hybrid_annealing  # noqa: E402
from src.utils.cluster import available_cores
from src.utils.objective import mixture_weights, max_fixed_points  # noqa: E402

# Which arm this run evaluates, mirroring the switch run_qsa.py and run_basin.py
# already carry. `run_annealing_hybrid.py` sets it and re-enters here, so the
# guided and guided-bandit arms share the restart loop, the S recomputation and
# the skip logic and differ only in the search call and the pickle.
VARIANT = os.environ.get("SYM_SA_VARIANT", "sgsa").lower()
if VARIANT not in ("sgsa", "hybrid"):
    raise SystemExit(f"SYM_SA_VARIANT must be 'sgsa' or 'hybrid', got {VARIANT!r}")
ALGORITHM = "annealing_centrality" if VARIANT == "sgsa" else "annealing_hybrid"

# Load optimized hyperparameters
HYPERPARAMS_PATH = hyperparams_path(
    "sa_centrality" if VARIANT == "sgsa" else "sa_hybrid")
with open(HYPERPARAMS_PATH, 'rb') as f:
    BEST_PARAMS = pickle.load(f)
    
print(f"Loaded optimized hyperparameters: {BEST_PARAMS}")

def process_graph(graph_file, graph_idx, steps, num_restarts=5, seed=42,
                  patience=None, max_fp=None):
    """Process a single graph using annealing with centrality.
    
    Args:
        graph_file: Path to the pickle file containing the graph.
        graph_idx: Index of the graph in the pickle file.
        steps: Number of annealing steps.
        num_restarts: Number of times to run the annealing algorithm.
        seed: Random seed for reproducibility.
        
    Returns:
        Dictionary containing the results.
    """
    print(f"Processing {graph_file}, graph index {graph_idx} with {num_restarts} restarts")
    
    try:
        # Load graph
        with open(graph_file, 'rb') as f:
            graphs = pickle.load(f)
            A = graphs[graph_idx]
        
        # Extract info from filename
        graph_type = os.path.basename(os.path.dirname(graph_file))
        
        total_start_time = time.time()
        
        # Run annealing algorithm multiple times
        all_permutations = []
        all_values = []
        all_fixed_points = []
        all_run_times = []
        # What one recorded restart is allowed to spend, in annealing steps. For
        # the plain arm that is `steps` straight from the tuned pickle; the
        # hybrid arm has no `steps` key at all (it budgets in steps *spent*, see
        # below) and stores None there, so this is filled in inside the loop.
        iters_per_restart = steps

        for i in range(num_restarts):
            run_seed = restart_seed(graph_file, graph_idx, i, seed)
            np.random.seed(run_seed)
            
            run_start_time = time.time()
            inner_runs = BEST_PARAMS.get('runs', 4)
            if VARIANT == "hybrid":
                # Annealing stops on stagnation, so `runs * steps` bounds
                # nothing: the arm's real ceiling is steps *spent*, set to what
                # the plain annealer spends on a graph this size (see
                # SPEND_PER_NODE in scripts/hyperopt_sa_centrality.py) and
                # enforced inside `hybrid_annealing`. Both numbers come from the
                # tuned pickle so the runner cannot spend a budget the search did
                # not select under.
                spend = (BEST_PARAMS.get('plain_runs', 4)
                         * BEST_PARAMS.get('spend_per_node', 2000)
                         * A.shape[0])
                per_run = spend // inner_runs
                # The budget the restart actually ran under, so the timing table
                # can divide by it. `steps` is None for this arm.
                iters_per_restart = spend
                stats = {}
                permutation, _ = hybrid_annealing(
                    A,
                    steps=per_run,
                    patience=patience,
                    temp=BEST_PARAMS['temp'],
                    runs=inner_runs,
                    division_constant=BEST_PARAMS['division_constant'],
                    # `probability_constant` is per arm, not global -- it is the
                    # guidance strength the bandit selects over.
                    centrality_type=BEST_PARAMS.get('centrality_type',
                                                    'eigenvector'),
                    weights=mixture_weights(BEST_PARAMS),
                    arms=BEST_PARAMS.get('arms', SA_DEFAULT_ARMS),
                    policy=BEST_PARAMS.get('policy', 'racing'),
                    r0_frac=BEST_PARAMS.get('r0_frac', 0.5),
                    ucb_c=BEST_PARAMS.get('ucb_c', 1.0),
                    budget=inner_runs * per_run,
                    step_budget=spend,
                    seed=run_seed,
                    stats=stats,
                    fp=(max_fixed_points(A.shape[0]) if max_fp is None else max_fp),
                )
                # Which arm won is the evidence for the instance-dependence
                # claim, so it is printed per run and not only aggregated.
                print(f"    Run {i+1}: arm={stats.get('selected_arm')} "
                      f"pulls={stats.get('arm_pulls')}")
            else:
                permutation, optimizer_value = annealing(
                    A,
                    steps=steps,
                    patience=patience,
                    temp=BEST_PARAMS['temp'],
                    # Inner restarts, distinct from --restarts (the 5 recorded
                    # runs) and matching plain SA. Read from the pickle so the
                    # runner cannot spend a budget the search did not select
                    # under.
                    runs=inner_runs,
                    division_constant=BEST_PARAMS['division_constant'],
                    probability_constant=BEST_PARAMS["probability_constant"],
                    # The searched blend: "all", "mixture", or one measure.
                    centrality_type=BEST_PARAMS.get('centrality_type', 'all'),
                    weights=mixture_weights(BEST_PARAMS),
                    # See run_annealing.py: the 0.25n admissibility cap.
                    fp=(max_fixed_points(A.shape[0]) if max_fp is None else max_fp),
                )
            run_time = time.time() - run_start_time
            
            # Recompute the symmetry value using Frobenius norm
            N = A.shape[0]
            P = np.zeros((N, N))
            P[np.arange(N), permutation] = 1
            PAP = P @ A @ P.T
            value = np.linalg.norm(A - PAP, ord="fro") ** 2 / (N * (N - 1))
            
            # Count fixed points (nodes that remain in the same position)
            num_fixed_points = sum(i == p for i, p in enumerate(permutation))
            
            # Store results for this run
            all_permutations.append(permutation)
            all_values.append(value)
            all_fixed_points.append(num_fixed_points)
            all_run_times.append(run_time)
            
            print(f"  Run {i+1}/{num_restarts}: value={value:.4f}, fixed points={num_fixed_points}, time={run_time:.2f}s")
        
        total_time = time.time() - total_start_time
        
        # Find the best, average, and worst values
        min_idx = np.argmin(all_values)
        max_idx = np.argmax(all_values)
        median_value = np.median(all_values)
        
        # Find the exact median value index
        median_value_idx = np.argsort(all_values)[len(all_values) // 2]
        
        # Best permutation is the one with minimum value
        best_permutation = all_permutations[min_idx]
        best_value = all_values[min_idx]
        best_fixed_points = all_fixed_points[min_idx]
        
        # Get the fixed points for min, median, max values
        min_value_fixed_points = all_fixed_points[min_idx]
        median_value_fixed_points = all_fixed_points[median_value_idx]
        max_value_fixed_points = all_fixed_points[max_idx]
        
        print(f"  Summary for graph {graph_idx}:")
        print(f"    Min value: {best_value:.4f} with {min_value_fixed_points} fixed points")
        print(f"    Median value: {median_value:.4f} with {median_value_fixed_points} fixed points")
        print(f"    Max value: {all_values[max_idx]:.4f} with {max_value_fixed_points} fixed points")
        print(f"    Total time: {total_time:.2f}s")
        
        # Get output paths and save all permutations from multiple runs to a single file
        _, _, _, pickle_base_name = get_permutation_output_paths(graph_file, graph_idx, graph_type, ALGORITHM)
        
        # Save all permutations to the same CSV file with run information
        csv_file = save_permutation_result(
            best_permutation, 
            graph_file, 
            graph_idx, 
            graph_type, 
            ALGORITHM,
            all_permutations=all_permutations,
            all_values=all_values,
            all_fixed_points=all_fixed_points
        )
        
        print(f"  Saved all {num_restarts} permutations to {csv_file}")
        
        # Create a list of all permutations to save
        all_perms = []
        for i in range(num_restarts):
            perm_dict = {
                'permutation': all_permutations[i],
                'value': all_values[i],
                'fixed_points': all_fixed_points[i],
                'run': i
            }
            all_perms.append(perm_dict)
        
        return {
            'file': graph_file,
            'index': graph_idx,
            'permutation': best_permutation,  # Best permutation
            'time': np.mean(all_run_times),   # Average runtime per run
            'total_time': total_time,         # Total time for all runs
            'value': best_value,              # Best value
            'graph_type': graph_type,
            'base_name': pickle_base_name,
            'n_iter': iters_per_restart,
            'fixed_points': best_fixed_points,
            'all_permutations': all_perms,    # Store all permutations and their metrics
            'median_value': median_value,
            'max_value': all_values[max_idx],
            'min_value_fixed_points': min_value_fixed_points,
            'median_value_fixed_points': median_value_fixed_points,
            'max_value_fixed_points': max_value_fixed_points,
            'restarts': num_restarts,
        }
    
    except Exception as e:
        print(f"Error processing {graph_file}, graph {graph_idx}: {e}")
        traceback.print_exc()
        return None

def main():
    """Process all test graphs with annealing centrality search."""
    parser = argparse.ArgumentParser(description="Run annealing centrality search on test graphs")
    # Default from the tuned pickle, so the runner cannot evaluate at a budget
    # the search did not select under. The cap is nominal -- `patience` stops the
    # run long before it -- and SA's cooling law depends on the step index alone,
    # never on the total, so the schedule of every step that does run is
    # unaffected by where the cap sits.
    parser.add_argument("--steps", type=int, default=BEST_PARAMS.get("steps", 1000000),
                        help=f"Cap on annealing steps (default: {BEST_PARAMS.get('steps', 1000000)}, from the tuned pickle)")
    parser.add_argument("--patience", type=int, default=BEST_PARAMS.get("patience", 40000),
                        help=f"Stop a run after this many steps without improvement (default: {BEST_PARAMS.get('patience', 40000)})")
    parser.add_argument("--restarts", type=int, default=5, help="Number of times to run annealing (default: 5)")
    parser.add_argument("--temp", type=float, help=f"Temperature parameter (default: {BEST_PARAMS['temp']})")
    parser.add_argument("--division-constant", type=float, 
                        help=f"Division constant for similarity matrix (default: {BEST_PARAMS['division_constant']})")
    parser.add_argument("--centrality-type", type=str,
                        choices=["all", "mixture", "eigenvector", "betweenness",
                                 "degree", "clustering"],
                        help=f"Guidance blend (default: {BEST_PARAMS.get('centrality_type', 'all')}; "
                             "a single measure name overrides the searched blend, "
                             "in which case the tuned mixture weights are ignored)")
    parser.add_argument("--graph-type", type=str, help="Only process specific graph type (BA, ER, LRM_ER_rewired)")
    parser.add_argument("--file", type=str, help="Only process specific file (full path)")
    parser.add_argument("--index", type=int, help="Only process specific graph index")
    parser.add_argument("--max-fixed-points", type=int, default=None,
                        help="Cap on tr(P) (default: the adopted 0.25n cap; 0 is the derangement arm)")
    parser.add_argument("--no-parallel", action="store_true", help="Disable parallel processing")
    parser.add_argument("--all", action="store_true", help="Process all files in data/test directory")
    add_shard_args(parser)
    args = parser.parse_args()
    
    # Override hyperparameters if specified
    if args.temp is not None:
        BEST_PARAMS['temp'] = args.temp
    if args.division_constant is not None:
        BEST_PARAMS['division_constant'] = args.division_constant
    if args.centrality_type is not None:
        BEST_PARAMS['centrality_type'] = args.centrality_type
        
    print(f"Using hyperparameters: {BEST_PARAMS}")
    
    # If no arguments are provided or --all is specified, process all files
    if args.all:
        print("Processing all files in data/test directory")
        args.graph_type = None  # Process all graph types
    
    if args.file:
        if not os.path.exists(args.file):
            print(f"Error: File {args.file} does not exist")
            return
        graph_type = os.path.basename(os.path.dirname(args.file))
        all_files = {graph_type: [args.file]}
    else:
        all_files = get_all_test_files(args.graph_type)
    
    print(f"Found {sum(len(files) for files in all_files.values())} test files across {len(all_files)} graph types")
    
    # Determine parallelism
    use_parallel = not args.no_parallel
    if use_parallel:
        num_cpus = available_cores(reserve=1)
        print(f"Using {num_cpus} CPU cores for parallel processing")
    else:
        print("Running in single-process mode (no parallelism)")
    
    # Collect tasks
    all_tasks = []
    file_results = {}
    
    for graph_type, file in shard_cells(all_files, args.num_tasks, args.task_index):
        try:
            with open(file, 'rb') as f:
                data = pickle.load(f)
            num_graphs = len(data)
            print(f"  {file}: {num_graphs} graphs")

            for graph_idx in range(num_graphs):
                if args.index is not None and graph_idx != args.index:
                    continue
                if is_already_processed(file, graph_idx, graph_type, algorithm=ALGORITHM):
                    print(f"  Skipping already processed graph {graph_idx} in {file}")
                    continue
                all_tasks.append((file, graph_idx))
        except Exception as e:
            print(f"  Error loading {file}: {e}")
            traceback.print_exc()
    
    print(f"Scheduled {len(all_tasks)} total graph processing tasks")
    if not all_tasks:
        print("No tasks to run. Exiting.")
        return
     # Process graphs
    results = []
    file_results = {}
    
    if use_parallel and len(all_tasks) > 1:
        with multiprocessing.Pool(processes=num_cpus) as pool:
            process_args = [(file, idx, args.steps, args.restarts, 42 + idx, args.patience, args.max_fixed_points) for file, idx in all_tasks]
            try:
                for result in pool.starmap(process_graph, process_args):
                    if result:
                        results.append(result)
                        if result['file'] not in file_results:
                            file_results[result['file']] = []
                        file_results[result['file']].append(result)
            except KeyboardInterrupt:
                print("\nReceived keyboard interrupt. Shutting down workers...")
                pool.terminate()
                pool.join()
                sys.exit(1)
    else:
        for file, idx in all_tasks:
            try:
                result = process_graph(file, idx, args.steps, args.restarts, 42 + idx, args.patience, args.max_fixed_points)
                if result:
                    results.append(result)
                    if result['file'] not in file_results:
                        file_results[result['file']] = []
                    file_results[result['file']].append(result)
            except KeyboardInterrupt:
                print("\nReceived keyboard interrupt. Stopping processing...")
                sys.exit(1)
    
    # Collect and save results
    print("\nCollecting results by file...")
    successful_files = 0
    total_graphs = 0
    total_fixed_points = 0
    total_time = 0
    
    for file, file_result_list in file_results.items():
        if file_result_list:
            try:
                collect_results_for_file(file_result_list, algorithm=ALGORITHM)
                successful_files += 1
                total_graphs += len(file_result_list)
                total_fixed_points += sum(r['fixed_points'] for r in file_result_list)
                total_time += sum(r['time'] for r in file_result_list)
            except Exception as e:
                print(f"Error collecting results for {file}: {e}")
                traceback.print_exc()
    
    # Print summary statistics
    if total_graphs > 0:
        avg_fixed_points = total_fixed_points / total_graphs
        avg_time = total_time / total_graphs
        print("\nSummary Statistics:")
        print(f"Successfully processed {successful_files} files")
        print(f"Total graphs processed: {total_graphs}")
        print(f"Average fixed points per graph: {avg_fixed_points:.2f}")
        print(f"Average processing time per graph: {avg_time:.2f} seconds")
        print(f"Total processing time: {total_time:.2f} seconds")
    
    print("Done!")

if __name__ == "__main__":
    main()