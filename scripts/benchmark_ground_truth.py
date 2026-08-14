#!/usr/bin/env python3
"""Score benchmark-network solutions against the exact automorphism group.

The synthetic families are scored on S' and the connectomes on S' plus agreement with
``pi_LR``. The benchmark networks support something stronger, because their group is
known exactly: a **pass/fail** criterion the reader can re-check.

Per (network, method, restart):

* ``exact`` -- ``S' == 0`` and the permutation is not the identity, re-verified as
  ``A == P A P^T`` rather than trusted from the stored score. This is the criterion.
* ``orbit_consistent`` -- every moved node maps inside its own orbit. An exact
  automorphism satisfies this by definition; a *near* miss that satisfies it is a
  method that found the right structure and stopped early, which is a different failure
  from one that moved nodes across orbits.
* ``orbit_recovery`` -- of the nodes in non-trivial orbits, the fraction moved inside
  their orbit. The graded version of the above, and the number to report for methods
  that never reach zero.
A rate of exact hits is blind on its own: it scores a permutation that misplaces two
nodes the same as one that misplaces two hundred. Three graded columns say *how far
from an automorphism* a miss landed:

* ``misplaced_edges`` -- ``D / 2``, the number of node pairs on which ``A`` and
  ``P A P^T`` disagree. The raw count behind S', in units a reader can hold: "wrong
  about 6 of the 2742 edges".
* ``defective_nodes`` -- how many nodes are incident to at least one such pair. A
  permutation can be wrong about many edges through few nodes, and that is the case
  the exact-hit rate hides.
* ``nodes_to_fix`` -- the exact distance to the nearest automorphism,
  ``n - max_{g in Aut} |{i : perm[i] == g[i]}|``, i.e. the smallest number of nodes
  whose image would have to change to make the permutation exact. Zero iff ``exact``.
  It needs the whole group, so it is computed only where the group is enumerable
  (jazz, 128 elements) and is NaN elsewhere -- an approximation over a sample would
  be an upper bound wearing the name of a distance.

* ``moved_pendant_share`` -- how much of the recovered symmetry is degree-1 leaves.
  Without it, "recovered an automorphism" on the power grid (225 of 348 orbits are
  pendant-only) reads the same as on jazz (0 of 7), and it is not the same result.

Usage
-----
    python scripts/benchmark_ground_truth.py \
        --solutions-dir solutions_bench --prefix bench

Writes ``results/{prefix}_runs.csv`` (one row per restart) and
``results/{prefix}_summary.csv`` (one row per network x method).
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.utils.automorphisms import enumerate_group, is_automorphism  # noqa: E402
from src.utils.objective import symmetry_metrics  # noqa: E402

GRAPH_ROOT = "data/real/graphs/BENCH"


def load_network(name, graph_root):
    directory = os.path.join(PROJECT_ROOT, graph_root, name)
    pickles = [f for f in sorted(os.listdir(directory)) if f.endswith(".p")]
    if len(pickles) != 1:
        raise SystemExit(f"{name}: expected one pickle in {directory}, found {pickles}")
    with open(os.path.join(directory, pickles[0]), "rb") as handle:
        A = pickle.load(handle)[0]
    with open(os.path.join(directory, f"{name}_automorphisms.json")) as handle:
        record = json.load(handle)
    orbits = np.asarray(record["orbits"], dtype=int)

    # `{NAME}_generators.npy` is a local artifact, not tracked -- 8 MB for the power
    # grid alone -- so a tree without it still scores, just without `nodes_to_fix`.
    group = None
    gen_path = os.path.join(directory, f"{name}_generators.npy")
    if os.path.exists(gen_path):
        group = enumerate_group(A.shape[0], np.load(gen_path))
    return A, record, orbits, group, os.path.splitext(pickles[0])[0]


def score_run(A, perm, orbits, degrees, group=None):
    n = A.shape[0]
    identity = np.arange(n)
    P = np.eye(n)[perm]
    metrics = symmetry_metrics(A, P)

    # The residual itself, not its norm: which pairs the permutation is wrong about.
    residual = A - P @ A @ P.T
    wrong = np.abs(residual) > 1e-9
    misplaced_edges = int(wrong.sum() // 2)
    defective_nodes = int(wrong.any(axis=1).sum())
    nodes_to_fix = (int(n - (group == perm[None, :]).sum(axis=1).max())
                    if group is not None else float("nan"))

    # Recomputed, never read from the CSV: an "exact automorphism found" claim has to
    # survive an independent check of the definition itself.
    is_identity = bool(np.array_equal(perm, identity))
    exact = bool(metrics["D"] == 0.0) and not is_identity
    if exact:
        assert is_automorphism(A, perm), "D == 0 but the edge set is not preserved"

    moved = perm != identity
    orbit_sizes = np.bincount(orbits, minlength=orbits.max() + 1)
    in_nontrivial = orbit_sizes[orbits] > 1

    inside = orbits[perm] == orbits
    orbit_consistent = bool(np.all(inside[moved])) if moved.any() else False
    recovery = (float(np.mean(moved[in_nontrivial] & inside[in_nontrivial]))
                if in_nontrivial.any() else float("nan"))
    moved_pendant = (float(np.mean(degrees[moved] == 1)) if moved.any() else float("nan"))

    return {
        "S": metrics["S"],
        "S_prime": metrics["S_prime"],
        "D": metrics["D"],
        "fixed_points": metrics["fixed_points"],
        "n_moved": int(moved.sum()),
        "misplaced_edges": misplaced_edges,
        "defective_nodes": defective_nodes,
        "nodes_to_fix": nodes_to_fix,
        "is_identity": is_identity,
        "exact": exact,
        "orbit_consistent": orbit_consistent,
        "orbit_recovery": recovery,
        "moved_pendant_share": moved_pendant,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solutions-dir", default="solutions_bench",
                       help="tree the runners wrote (SOLUTIONS_DIR of the run)")
    parser.add_argument("--graph-root", default=GRAPH_ROOT)
    parser.add_argument("--prefix", default="bench", help="stem of the output CSVs")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    sol_root = os.path.join(PROJECT_ROOT, args.solutions_dir)
    if not os.path.isdir(sol_root):
        raise SystemExit(f"no solutions tree at {sol_root}")

    networks = sorted(d for d in os.listdir(os.path.join(PROJECT_ROOT, args.graph_root))
                     if os.path.isdir(os.path.join(PROJECT_ROOT, args.graph_root, d)))
    cache = {name: load_network(name, args.graph_root) for name in networks}

    rows = []
    for method in sorted(os.listdir(sol_root)):
        for name in networks:
            perm_dir = os.path.join(sol_root, method, name, "Permutations")
            if not os.path.isdir(perm_dir):
                continue
            A, record, orbits, group, stem = cache[name]
            degrees = A.sum(axis=1).astype(int)
            for csv_name in sorted(os.listdir(perm_dir)):
                if not csv_name.endswith(".csv"):
                    continue
                table = pd.read_csv(os.path.join(perm_dir, csv_name))
                node_cols = [c for c in table.columns if c.startswith("Node_")]
                if len(node_cols) != A.shape[0]:
                    raise SystemExit(
                        f"{csv_name}: {len(node_cols)} node columns against n={A.shape[0]}")
                for _, run in table.iterrows():
                    perm = run[node_cols].to_numpy(dtype=int)
                    scored = score_run(A, perm, orbits, degrees, group)
                    rows.append({
                        "network": name,
                        "method": method,
                        "domain": record["domain"],
                        "n": record["n"],
                        # Carried per row so a consumer can normalise `misplaced_edges`
                        # by the network's own edge count without re-reading the JSON.
                        "m": record["m"],
                        "density": record["density"],
                        "log10_aut_order": record["log10_aut_order"],
                        "run": int(run["Run"]),
                        "stored_value": float(run["Value"]),
                        **scored,
                    })

    if not rows:
        raise SystemExit(f"no permutation CSVs found under {sol_root}")

    runs = pd.DataFrame(rows)
    # The runners' ``Value`` column is the **raw** S = D/(n(n-1)), not the reported S'
    # -- verified against run_tabu output on jazz, where Value 0.08542 is S against
    # S' 0.08862 at F=38. Checking it anyway, because it is the only way to catch a
    # table that describes a different permutation than the one on disk.
    drift = float((runs["stored_value"] - runs["S"]).abs().max())
    assert drift < 1e-9, f"stored Value drifts from recomputed S by {drift:.3g}"

    summary = (runs.groupby(["network", "method"])
               .agg(m=("m", "first"),
                    runs_n=("run", "size"),
                    exact_runs=("exact", "sum"),
                    exact_rate=("exact", "mean"),
                    best_sprime=("S_prime", "min"),
                    median_sprime=("S_prime", "median"),
                    orbit_consistent_rate=("orbit_consistent", "mean"),
                    mean_orbit_recovery=("orbit_recovery", "mean"),
                    median_misplaced_edges=("misplaced_edges", "median"),
                    min_misplaced_edges=("misplaced_edges", "min"),
                    median_defective_nodes=("defective_nodes", "median"),
                    min_nodes_to_fix=("nodes_to_fix", "min"),
                    median_nodes_to_fix=("nodes_to_fix", "median"),
                    median_fixed_points=("fixed_points", "median"),
                    mean_moved_pendant_share=("moved_pendant_share", "mean"))
               .reset_index())

    out_dir = os.path.join(PROJECT_ROOT, args.results_dir)
    os.makedirs(out_dir, exist_ok=True)
    runs_path = os.path.join(out_dir, f"{args.prefix}_runs.csv")
    summary_path = os.path.join(out_dir, f"{args.prefix}_summary.csv")
    runs.to_csv(runs_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(summary.to_string(index=False))
    print(f"\nwrote {os.path.relpath(runs_path, PROJECT_ROOT)} "
          f"and {os.path.relpath(summary_path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
