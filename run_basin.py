#!/usr/bin/env python3

import os
import sys
import pickle
import numpy as np
import time
import argparse
import multiprocessing
import traceback
from tqdm import tqdm
import torch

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

# Import BASIN algorithm
from src.basin.opt import BASIN, multi_restart  # noqa: E402
from src.basin.hybrid import DEFAULT_ARMS as BASIN_DEFAULT_ARMS  # noqa: E402
from src.basin.hybrid import hybrid_basin  # noqa: E402
from src.utils.cluster import available_cores
from src.utils.objective import guidance_matrices, mixture_weights  # noqa: E402

# Which arm this run evaluates, mirroring scripts/hyperopt_basin.py. The guided
# and guided-bandit arms are the same solver under a centrality term, so all
# three share this runner and differ only in the pickle they load, the allocation
# of the restarts and the solutions directory they write.
VARIANT = os.environ.get("SYM_BASIN_VARIANT", "basin").lower()
if VARIANT not in ("basin", "sgbasin", "hybrid"):
    raise SystemExit(
        f"SYM_BASIN_VARIANT must be 'basin', 'sgbasin' or 'hybrid', "
        f"got {VARIANT!r}")
ALGORITHM = {"basin": "basin", "sgbasin": "basin_centrality",
             "hybrid": "basin_hybrid"}[VARIANT]

# Load optimized hyperparameters
HYPERPARAMS_PATH = hyperparams_path(ALGORITHM)
HYPERPARAMS_DIR = os.path.dirname(HYPERPARAMS_PATH)

try:
    # Try to load the parameters file
    with open(HYPERPARAMS_PATH, 'rb') as f:
        DEFAULT_PARAMS = pickle.load(f)
    print(f"Loaded hyperparameters from: {HYPERPARAMS_PATH}")
except (FileNotFoundError, EOFError):
    print(f"Warning: Could not load hyperparameters from {HYPERPARAMS_PATH}, using default values")
    DEFAULT_PARAMS = {}

# We'll use the same parameters for all graph sizes
def get_params():
    """Get the hyperparameters for BASIN algorithm."""
    return DEFAULT_PARAMS

# We'll configure the parameters for each graph individually in the process_graph function


def _init_worker():
    """Keep each spawned graph worker single-threaded.

    pbs/env.sh exports OMP_NUM_THREADS=1, which covers BLAS, but torch caches
    its own intraop thread count at import and does not always take it from the
    OMP variable. With 31 workers on 32 cores, a worker that starts 64 intraop
    threads turns the node into a thrash test.
    """
    torch.set_num_threads(1)


def process_graph(args_tuple):
    """Process a single graph using BASIN with multiple restarts.
    
    Args:
        args_tuple: Tuple of (graph_file, graph_idx, steps, num_restarts, seed)
    """
    graph_file, graph_idx, steps, num_restarts, seed, rounding = args_tuple

    try:
        # Load graph
        with open(graph_file, 'rb') as f:
            graphs = pickle.load(f)
            A = graphs[graph_idx]
        
        # Get graph size and parameters
        params = get_params()
        
        # Extract parameter values
        # The V2 searches (hyperopt_common.save_best) write a *resolved* "m"
        # alongside m_is_ratio; V1 pickles carry the raw Optuna keys m_float /
        # m_int. Prefer the resolved key and fall back to the V1 pair, so both
        # formats load. Without this a V2 pickle matched neither key and ran
        # with the m=10 default instead of the tuned embedding dimension.
        if "m" in params:
            m_param = params["m"] if params.get("m_is_ratio", True) else int(params["m"])
        else:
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
            "lambda_l2": lambda_l2,
            "lambda_ortho": lambda_ortho,
            # V1 pickles predate this key and had constrain_ortho=False anyway,
            # so the default reproduces them exactly.
            "ortho_form": params.get("ortho_form", "column"),
            # "standard" is the published behaviour; "wide" adds the sharpened
            # roundings described in BASIN.evaluate. Since the wide pool is a
            # superset scored by the same criterion, the two can be compared
            # directly and the wide arm can only match or beat the standard one.
            "rounding": rounding,
            "scheduler_factor": scheduler_factor,
            "scheduler_patience": params.get("scheduler_patience", 10) if params.get("use_scheduler", True) else 100,
            "init_method": params.get("init_method", "random"),
            # 0 on the plain arm, which leaves the term out of the loss
            # entirely, so a plain pickle replays exactly as before.
            "centrality_loss_weight": params.get("centrality_weight", 0.0),
        }

        # The guided arm's per-restart guidance, from the shared schedule and at
        # unit mean. `mixture_weights` raises rather than silently guessing
        # uniform when the pickle says "mixture" and carries no weights, so a
        # truncated pickle fails here instead of quietly evaluating a
        # configuration nobody selected.
        # On the hybrid arm the weight *is* the arm, set per pull by the bandit,
        # so the schedule built here would be a second, conflicting source of
        # guidance. The config weight is zeroed for the same reason.
        if VARIANT == "hybrid":
            config["centrality_loss_weight"] = 0.0

        guidance = None
        if VARIANT != "hybrid" and config["centrality_loss_weight"] > 0.0:
            guidance = [
                torch.tensor(M, dtype=torch.float32)
                for M in guidance_matrices(
                    A,
                    params["centrality_type"],
                    int(DEFAULT_PARAMS.get("n_runs", 1)),
                    mixture_weights(params),
                    params.get("centrality_division_constant", 1.0),
                )
            ]

        # Extract info from filename
        graph_type = os.path.basename(os.path.dirname(graph_file))
        
        # Run BASIN algorithm
        total_start_time = time.time()
        
        # Track all permutations and metrics from multiple runs
        all_permutations = []
        all_values = []
        all_fixed_points = []
        all_run_times = []
        
        # Set up random number generator for seeds
        rng = np.random.default_rng(restart_seed(graph_file, graph_idx, 0, seed))
        seeds = rng.integers(0, 2**32, size=num_restarts)
        
        # Run optimization with multiple restarts
        best_permutation = None
        best_value = float('inf')
        best_fixed_points = 0
        
        for i, run_seed in enumerate(seeds):
            run_start_time = time.time()
            
            # Initialize a new optimizer for each run with a different seed
            optimizer = BASIN(
                A=A,
                # Was use_GPU=True unconditionally, which crashes on a CPU-only
                # host: BASIN builds torch.device("cuda") from this flag.
                # umbriel has no GPU (pbsnodes reports ngpus 0/0).
                use_GPU=torch.cuda.is_available() and os.environ.get("BASIN_USE_GPU") != "0",
                # The budget travels with the configuration rather than being
                # pinned here. V1 pinned 2000 while its search used 1000, so the
                # deployed configuration was selected under half the descent
                # budget it then ran with -- and learning rate couples with
                # iteration count, so that mismatch is a silent confound.
                # `steps` now defaults to the tuned pickle's max_iter.
                max_iter=steps,
                seed=run_seed,
                **config
            )
            
            # Inner restarts, best-of-k on S' (multi_restart ranks on S', since S
            # ranks a degenerate restart above a good one). The count comes from
            # the tuned pickle, so BASIN is evaluated with the budget it was
            # selected under, and matches the 4 the other families get.
            inner_runs = int(DEFAULT_PARAMS.get("n_runs", 1))
            if VARIANT == "hybrid":
                # Same restart count, same per-restart `max_iter`, asserted as
                # `budget` inside: the bandit reallocates the plain arm's budget
                # rather than being given more of it.
                stats = {}
                permutation, value, _ = hybrid_basin(
                    optimizer,
                    A=A,
                    runs=inner_runs,
                    centrality_type=params.get("centrality_type", "eigenvector"),
                    division_constant=params.get(
                        "centrality_division_constant", 1.0),
                    weights=mixture_weights(params),
                    arms=params.get("arms", BASIN_DEFAULT_ARMS),
                    policy=params.get("policy", "racing"),
                    r0_frac=params.get("r0_frac", 0.5),
                    ucb_c=params.get("ucb_c", 1.0),
                    budget=inner_runs * steps,
                    seed=int(run_seed),
                    stats=stats,
                )
                # Printed per run: which arm won is the direct evidence for the
                # instance-dependence claim, independent of the S numbers.
                print(f"    Run {i + 1}: arm={stats.get('selected_arm')} "
                      f"pulls={stats.get('arm_pulls')}")
            else:
                permutation, value, _ = multi_restart(
                    optimizer=optimizer,
                    num_restarts=inner_runs,
                    centrality_matrix=guidance,
                    seed=int(run_seed),
                    verbose=False,
                )
            
            # Convert permutation matrix to vector
            perm_vector = np.argmax(permutation, axis=1)
            
            # Count fixed points
            fixed_points = sum(i == p for i, p in enumerate(perm_vector))
            
            run_time = time.time() - run_start_time
            
            # Store results
            all_permutations.append(perm_vector)
            all_values.append(value)
            all_fixed_points.append(fixed_points)
            all_run_times.append(run_time)
            
            # Update best result if needed
            if value < best_value:
                best_value = value
                best_permutation = perm_vector
                best_fixed_points = fixed_points
        
        # Calculate statistics
        median_value = np.median(all_values)
        max_value = np.max(all_values)
        
        # Find fixed points associated with min, median, and max values
        min_value_idx = np.argmin(all_values)
        max_value_idx = np.argmax(all_values)
        
        # Find the exact median value index
        median_value_idx = np.argsort(all_values)[len(all_values) // 2]
        
        min_value_fixed_points = all_fixed_points[min_value_idx]
        median_value_fixed_points = all_fixed_points[median_value_idx]
        max_value_fixed_points = all_fixed_points[max_value_idx]
        
        total_time = time.time() - total_start_time
        
        # Get output paths and save permutation
        _, _, _, pickle_base_name = get_permutation_output_paths(graph_file, graph_idx, graph_type, ALGORITHM)
        _ = save_permutation_result(
            best_permutation, 
            graph_file, 
            graph_idx, 
            graph_type, 
            ALGORITHM,
            all_permutations=all_permutations,
            all_values=all_values,
            all_fixed_points=all_fixed_points
        )
        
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
            'permutation': best_permutation,
            'time': sum(all_run_times),
            'total_time': total_time,
            'value': best_value,
            'graph_type': graph_type,
            'base_name': pickle_base_name,
            'n_iter': steps,
            'fixed_points': best_fixed_points,
            'all_permutations': all_perms,
            'median_value': median_value,
            'max_value': max_value,
            'min_value_fixed_points': min_value_fixed_points,
            'median_value_fixed_points': median_value_fixed_points,
            'max_value_fixed_points': max_value_fixed_points,
            'restarts': num_restarts
        }
    
    except Exception as e:
        # Return error info instead of printing
        return {
            'error': True,
            'file': graph_file,
            'index': graph_idx,
            'exception': str(e),
            'traceback': traceback.format_exc()
        }

def main():
    """Process all test graphs with BASIN algorithm."""
    parser = argparse.ArgumentParser(description="Run BASIN algorithm on test graphs")
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_PARAMS.get("max_iter", 40000),
        help=(
            "Maximum number of gradient iterations (default: "
            f"{DEFAULT_PARAMS.get('max_iter', 40000)}, read from the tuned "
            "pickle so tuning and evaluation cannot disagree). The cap is "
            "non-binding; early_stopping_patience does the stopping."
        ),
    )
    parser.add_argument("--graph-type", type=str, help="Only process specific graph type (BA, ER, LRM_ER_rewired)")
    parser.add_argument("--file", type=str, help="Only process specific file (full path)")
    parser.add_argument("--index", type=int, help="Only process specific graph index")
    parser.add_argument("--parallel", action="store_true", help="Enable parallel processing (may be unreliable with BASIN/PyTorch)")
    parser.add_argument("--all", action="store_true", help="Process all files in data/test directory")
    parser.add_argument("--restarts", type=int, default=5, help="Number of times to run the algorithm with different seeds (default: 5)")
    parser.add_argument("--rounding", choices=["standard", "wide"], default="standard",
                        help="Rounding candidate pool: the three published roundings, "
                             "or those plus the sharpened variants (default: standard)")
    add_shard_args(parser)
    args = parser.parse_args()
    
    print(f"Using hyperparameters from: {HYPERPARAMS_PATH}")
    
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
    
    # Determine parallelism (default: disabled due to PyTorch/BASIN multiprocessing issues)
    use_parallel = args.parallel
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
        # Disable PyTorch threading to avoid conflicts
        import torch
        torch.set_num_threads(1)

        # Spawn, not fork. torch is imported at module scope here, so by the
        # time the pool is built the autograd engine has already started its
        # threads, and forking such a process raises
        #   RuntimeError: Unable to handle autograd's threading in combination
        #   with fork-based multiprocessing
        # on torch 2.9 -- which is why --parallel was documented as unreliable
        # and every production run so far fell back to one core out of 32.
        # process_graph takes its whole configuration in the argument tuple and
        # reads no state set in __main__, so a clean interpreter per worker is
        # safe. Each worker re-imports torch (~1 s), amortised over 1092 graphs.
        ctx = multiprocessing.get_context(os.environ.get("SYM_MP_START", "spawn"))
        with ctx.Pool(processes=num_cpus, initializer=_init_worker) as pool:
            process_args = [(file, idx, args.steps, args.restarts, 42 + idx, args.rounding) for file, idx in all_tasks]
            
            # Use imap_unordered for better progress tracking with tqdm
            with tqdm(total=len(all_tasks), desc="Processing graphs", unit="graph", position=0, leave=True) as pbar:
                for result in pool.imap_unordered(process_graph, process_args, chunksize=1):
                    if result:
                        if result.get('error'):
                            tqdm.write(f"Error processing {result['file']}, graph {result['index']}: {result['exception']}")
                        else:
                            results.append(result)
                            if result['file'] not in file_results:
                                file_results[result['file']] = []
                            file_results[result['file']].append(result)
                    pbar.update(1)
    else:
        # Create a progress bar for sequential processing
        for file, idx in tqdm(all_tasks, desc="Processing graphs", unit="graph"):
            result = process_graph((file, idx, args.steps, args.restarts, 42 + idx, args.rounding))
            if result:
                if result.get('error'):
                    print(f"\nError processing {result['file']}, graph {result['index']}: {result['exception']}")
                    if result.get('traceback'):
                        print(result['traceback'])
                else:
                    results.append(result)
                    if result['file'] not in file_results:
                        file_results[result['file']] = []
                    file_results[result['file']].append(result)
    
    # Collect and save results
    print("\nCollecting results by file...")
    for file, file_result_list in file_results.items():
        if file_result_list:
            collect_results_for_file(file_result_list, algorithm=ALGORITHM)
    
    print(f"Processed {len(results)} graphs in total.")
    print("Done!")

if __name__ == "__main__":
    main()
