"""Aggregate the per-graph result files into one table for analyse.Rmd.

Besides concatenating the timing CSVs this recomputes the across-restart order
statistics against S', because the runners do not. Every ``run_*.py`` scores a
restart with

    value = ||A - PAP^T||_F^2 / (n(n-1))

i.e. S, and then picks its best restart with ``np.argmin`` over those values.
The paper reports S', which divides by ``n(n-1) - F(F-1)`` instead, so the two
metrics disagree exactly when restarts differ in their number of fixed points:
a restart with more fixed points can win on S and lose on S'. Rescaling
``Min_Value`` afterwards -- what analyse.Rmd used to do -- therefore reports
"S' of the S-best restart" rather than the minimum of S', and the same for the
median and the max.

The per-restart values and fixed-point counts are all stored in
``{method}/{type}/Permutations/{method}_permutations_{stem}_sim{index}.csv``, so
the correct statistics can be recovered without rerunning anything. They are
added as ``SPrime_{min,median,max}`` alongside the original S columns, which are
kept so both metrics remain available.
"""

import argparse
import os
import pandas as pd
import numpy as np
import re
import sys
from pathlib import Path

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from repair_timing import HEADER, SIM_RE, cell_rows


def s_prime(s_value, fixed_points, n):
    """Convert S to S' for a permutation with `fixed_points` fixed points.

    S = D / (n(n-1)) and S' = D / (n(n-1) - F(F-1)), so the conversion only needs
    the ratio of the two denominators. Returns NaN where the S' denominator is
    non-positive, which happens only for the identity permutation.
    """
    full = n * (n - 1)
    denominator = full - fixed_points * (fixed_points - 1)
    return np.where(denominator > 0, s_value * full / denominator, np.nan)


def sprime_stats_for_file(timing_path, size):
    """Recompute the across-restart order statistics of S' for one timing file.

    Reads the per-restart CSVs that sit beside `timing_path` and returns a frame
    indexed the same way as the timing file (one row per Graph_Index), or None if
    the per-restart files are missing or not in the expected layout.
    """
    try:
        n = int(size)
    except (TypeError, ValueError):
        return None

    directory, basename = os.path.split(timing_path)
    # {method}_time_{stem}.csv  ->  {method}_permutations_{stem}_sim{index}.csv
    if "_time_" not in basename:
        return None
    method, stem = basename[: -len(".csv")].split("_time_", 1)
    perm_dir = os.path.join(directory, "Permutations")

    rows = []
    index = 0
    while True:
        perm_path = os.path.join(
            perm_dir, f"{method}_permutations_{stem}_sim{index}.csv"
        )
        if not os.path.exists(perm_path):
            break

        runs = pd.read_csv(perm_path)
        # V1 wrote at least one method's permutation files transposed and without
        # a header; there is nothing to recompute from those here.
        if not {"Value", "Fixed_Points"}.issubset(runs.columns):
            return None

        values = s_prime(
            runs["Value"].to_numpy(dtype=float),
            runs["Fixed_Points"].to_numpy(dtype=float),
            n,
        )
        fps = runs["Fixed_Points"].to_numpy(dtype=float)
        finite = np.isfinite(values)
        if not finite.any():
            return None
        values, fps = values[finite], fps[finite]

        order = np.argsort(values, kind="stable")
        # The median restart is the middle one in S' order, so that the reported
        # median score and the fixed-point count beside it describe the same run.
        median_at = order[(len(order) - 1) // 2]
        rows.append(
            {
                "Graph_Index": index,
                "SPrime_min": values[order[0]],
                "SPrime_median": values[median_at],
                "SPrime_max": values[order[-1]],
                "SPrime_min_fixed_points": fps[order[0]],
                "SPrime_median_fixed_points": fps[median_at],
                "SPrime_max_fixed_points": fps[order[-1]],
                "SPrime_n_runs": len(values),
            }
        )
        index += 1

    return pd.DataFrame(rows) if rows else None

def extract_graph_info(filename):
    """
    Extract graph type, size, density, and rewired parameter from the filename or path.
    Expected format may vary, but common patterns include:
    - {optimization_method}_{graph_type}_nNodes{size}_density{density}.csv
    - {optimization_method}_{graph_type}_{size}_{density}.csv
    - {optimization_method}_time_{graph_type}_nNodes{size}_density{density}.csv
    - For LRM_ER_rewired: may include rewired parameter like 'rew{value}'
    """
    basename = os.path.basename(filename)
    path_parts = filename.split(os.sep)
    
    # Extract optimization method from the directory structure
    # The solution tree spells the guided GA arm `GA-CG` on disk while every
    # table (and analyse.Rmd's `method_labels`) keys it as `ga_cg`, so the
    # directory name is canonicalised here rather than in each consumer.
    METHOD_DIR_ALIASES = {'GA-CG': 'ga_cg'}
    optimization_method = None
    for part in path_parts:
        part = METHOD_DIR_ALIASES.get(part, part)
        # The reported set.
        if part in ['annealing', 'annealing_centrality', 'annealing_hybrid', 'basin', 'basin_centrality', 'basin_hybrid', 'pso', 'pso_centrality', 'de', 'de_centrality', 'GA', 'ga_cg', 'random', 'qsa', 'qsa_centrality', 'qsa_hybrid', 'tabu', 'tabu_centrality', 'tabu_hybrid']:
            optimization_method = part
            break
    
    # Extract graph type from path
    graph_type = None
    for part in path_parts:
        # 'SC' is the real-connectome case study; it only
        # appears when the runners were pointed at data/real/graphs.
        if part in ['BA', 'ER', 'LRM_ER_rewired', 'MMM_swapped', 'SC']:
            graph_type = part
            break

    # If not found in path, try to extract from filename
    if not graph_type:
        # The MMM's solution filenames carry `MMM`, not the directory's
        # `MMM_swapped`, so both spellings have to match here.
        graph_type_match = re.search(r'_(BA|ER|LRM_ER_rewired|MMM_swapped|MMM|SC)_', basename)
        if graph_type_match:
            graph_type = graph_type_match.group(1)
            if graph_type == 'MMM':
                # One spelling in the collected table, whichever route found it.
                graph_type = 'MMM_swapped'
    
    # Extract size (nNodes parameter)
    size_match = re.search(r'nNodes(\d+)', basename)
    size = size_match.group(1) if size_match else 'unknown'
    
    # Extract density parameter
    density_match = re.search(r'density(\d+|OMSTk?\d*)', basename)
    density = density_match.group(1) if density_match else 'unknown'
    
    # The per-family difficulty axis. One column, two meanings, because they are
    # never compared across families: for LRM_ER_rewired it is the number of
    # rewired edges, for MMM_swapped the number of degree-preserving double-edge
    # swaps. BA and ER have no such axis and keep 0. Every table stratifies by
    # graph_type first, so the two can never be pooled by accident.
    rewired = 0  # Default value for all graphs
    if graph_type == 'LRM_ER_rewired':
        # Try to extract rewired parameter from filename (format like 'rew5')
        rewired_match = re.search(r'rew(\d+)', basename)
        if rewired_match:
            rewired = rewired_match.group(1)
    elif graph_type == 'MMM_swapped':
        pert_match = re.search(r'pert(\d+)', basename)
        if pert_match:
            rewired = pert_match.group(1)
    
    return graph_type, size, density, optimization_method, rewired

def cells_in_tree(base_dir):
    """Every cell that has restart files, as `(graph_dir, prefix, stem)`.

    The tree is enumerated from `Permutations/` rather than from the per-cell
    timing CSVs. A runner collects from the `file_results` of *that* invocation,
    so a resumed job never writes the timing file of a cell whose graphs an
    earlier job had already solved -- driving the aggregation off those files
    dropped such a cell from the table entirely and needed
    `scripts/repair_timing.py` to put it back. The restart files are the actual
    record of what was solved, so they are what the table is built from.

    The prefix is read off the filename rather than the method directory, since
    the two are not always spelled the same (`GA-CG/ga_cg_permutations_...`).
    """
    found = {}
    for method in sorted(os.listdir(base_dir)):
        mdir = os.path.join(base_dir, method)
        if not os.path.isdir(mdir):
            continue
        for graph_type in sorted(os.listdir(mdir)):
            gdir = os.path.join(mdir, graph_type)
            perm_dir = os.path.join(gdir, "Permutations")
            if not os.path.isdir(perm_dir):
                continue
            for name in os.listdir(perm_dir):
                hit = SIM_RE.search(name)
                if not hit:
                    continue
                base = name[: hit.start()]
                if "_permutations_" not in base:
                    continue
                prefix, stem = base.split("_permutations_", 1)
                found[(gdir, prefix, stem)] = True
    return sorted(found)


def cell_frame(gdir, prefix, stem):
    """One row per graph of a cell: measured timing where it exists, else rebuilt.

    `Timing_Reconstructed` is 1 for a row whose clock could not be recovered --
    the three time columns and `Iterations` are then NaN, so a table that reports
    execution time can exclude those rows explicitly instead of averaging over a
    silently smaller sample. Everything else in the row comes from the restart
    files either way, so the scores are never reconstructed, only the timing is
    absent.
    """
    perm_dir = os.path.join(gdir, "Permutations")
    rebuilt, _ = cell_rows(perm_dir, prefix, stem)
    if not rebuilt:
        return None
    rebuilt = pd.DataFrame(rebuilt, columns=HEADER).replace("", np.nan)

    timing_path = os.path.join(gdir, f"{prefix}_time_{stem}.csv")
    if not os.path.exists(timing_path):
        return rebuilt

    try:
        measured = pd.read_csv(timing_path)
    except Exception as exc:
        print(f"  unreadable timing file {timing_path} ({exc}), rebuilt instead")
        return rebuilt
    if "Graph_Index" not in measured.columns:
        return rebuilt
    if "Timing_Reconstructed" not in measured.columns:
        measured["Timing_Reconstructed"] = 0
    have = set(measured["Graph_Index"].astype(int))
    missing = rebuilt[~rebuilt["Graph_Index"].astype(int).isin(have)]
    if missing.empty:
        return measured
    return pd.concat([measured, missing], ignore_index=True).sort_values(
        "Graph_Index", kind="stable").reset_index(drop=True)


def collect_results(base_dir, output_file):
    """Collect every solved cell, add metadata, and combine into a single CSV."""
    all_results = []
    reconstructed_cells = 0

    for gdir, prefix, stem in cells_in_tree(base_dir):
        timing_path = os.path.join(gdir, f"{prefix}_time_{stem}.csv")
        try:
            df = cell_frame(gdir, prefix, stem)
            if df is None or df.empty:
                print(f"  no readable restart files for {prefix} {stem}")
                continue

            graph_type, size, density, optimization_method, rewired = \
                extract_graph_info(timing_path)

            # Order statistics under S', recomputed from the per-restart files
            # because the runners rank restarts by S. Merged on Graph_Index rather
            # than assumed row-aligned; a cell whose per-restart files are
            # unparseable simply gets NaNs and a warning.
            stats = sprime_stats_for_file(timing_path, size)
            if stats is None:
                print(f"  no per-restart S' recoverable for {timing_path}")
            else:
                df = df.merge(stats, on="Graph_Index", how="left")
                absent = int(df["SPrime_min"].isna().sum())
                if absent:
                    print(f"  {absent} graphs without per-restart data in {timing_path}")

            df['graph_type'] = graph_type
            df['size'] = size
            df['density'] = density
            df['optimization_method'] = optimization_method
            df['rewired'] = rewired
            df['source_file'] = os.path.basename(timing_path)

            all_results.append(df)
            rebuilt_rows = int(df.get("Timing_Reconstructed", pd.Series(0)).fillna(0).sum())
            reconstructed_cells += bool(rebuilt_rows)
            note = f"  ({rebuilt_rows} rows without a clock)" if rebuilt_rows else ""
            print(f"Processed: {timing_path}{note}")

        except Exception as e:
            print(f"Error processing {timing_path}: {e}")

    if not all_results:
        print("No solved cells found to process.")
        return

    combined_df = pd.concat(all_results, ignore_index=True)
    combined_df.to_csv(output_file, index=False)
    print(f"Combined results saved to {output_file}")
    print(f"Total rows: {len(combined_df)}")
    print(f"Cells with reconstructed timing rows: {reconstructed_cells}")


if __name__ == "__main__":
    base_directory = Path(__file__).parent.parent

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--solutions-dir",
        default="solutions",
        help="solutions tree to aggregate, relative to the repo root "
        "(default: solutions; use solutions_v2 for the revision runs)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="output CSV (default: results/combined_results.csv, or "
        "results/combined_results_{suffix}.csv for a non-default solutions tree)",
    )
    args = parser.parse_args()

    solutions_directory = os.path.join(base_directory, args.solutions_dir)

    if args.output:
        output_filepath = args.output
    elif args.solutions_dir.rstrip("/") == "solutions":
        output_filepath = os.path.join(base_directory, "results", "combined_results.csv")
    else:
        suffix = os.path.basename(args.solutions_dir.rstrip("/")).replace("solutions_", "")
        output_filepath = os.path.join(
            base_directory, "results", f"combined_results_{suffix}.csv"
        )

    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)

    collect_results(solutions_directory, output_filepath)
