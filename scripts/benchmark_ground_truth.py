#!/usr/bin/env python3
"""Score benchmark-network solutions against the exact automorphism group.

The synthetic families are scored on S' and the connectomes on S' plus agreement with
``pi_LR``. The benchmark networks support something stronger, because their group is
known exactly: a pass/fail criterion the reader can re-check.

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
* ``twin_nodes_to_fix`` -- the same distance to the nearest element of the *twin
  subgroup*, which is available on every network because that subgroup is a direct
  product of symmetric groups on the twin classes and the maximum therefore
  decomposes: a class ``C`` contributes ``|{i in C : perm[i] in C}|`` agreements, and
  every node outside a class contributes one iff it is fixed. No enumeration, O(n).
  Being a subgroup, it is an upper bound on ``nodes_to_fix`` and is reported under
  its own name rather than as a stand-in -- but a tight one: the twin classes carry
  ``10^34.55`` of PDZ's ``10^34.85`` and ``10^40.57`` of netscience's ``10^41.78``,
  and on jazz they are the whole group (``2^7 = 128``), which is the check that the
  two columns must agree there.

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

from src.utils.automorphisms import (  # noqa: E402
    enumerate_group,
    is_automorphism,
    lower_bound_from_twins,
)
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

    # The twin classes are recomputed rather than read: the JSON stores only their
    # count, and they are O(n) to rebuild from the adjacency.
    _, twin_classes = lower_bound_from_twins(A)
    twin_label = np.full(A.shape[0], -1, dtype=int)
    for k, members in enumerate(twin_classes):
        twin_label[np.asarray(members, dtype=int)] = k
    return A, record, orbits, group, twin_label, os.path.splitext(pickles[0])[0]


def twin_distance(perm, twin_label):
    """``n - max_{g in twin subgroup} |{i : perm[i] == g[i]}|``, exactly.

    The subgroup is ``prod_k Sym(C_k)`` acting as the identity off the classes, so
    the maximum separates. Inside a class any bijection is reachable, so every node
    whose image stays in its own class can be matched at once; outside, only a fixed
    point agrees with the identity.
    """
    perm = np.asarray(perm)
    in_class = twin_label >= 0
    agree_out = int(np.sum(~in_class & (perm == np.arange(perm.size))))
    agree_in = int(np.sum(in_class & (twin_label[perm] == twin_label)))
    return int(perm.size - agree_out - agree_in)


def score_run(A, perm, orbits, degrees, group=None, twin_label=None):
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
    twin_nodes_to_fix = (twin_distance(perm, twin_label)
                         if twin_label is not None else float("nan"))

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
        "twin_nodes_to_fix": twin_nodes_to_fix,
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
            A, record, orbits, group, twin_label, stem = cache[name]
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
                    scored = score_run(A, perm, orbits, degrees, group, twin_label)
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
    # The ``Value`` column follows two conventions, because the runners do.
    # The older ones (SA, TS, QSA, BASIN, GA, random) store the raw S = D/(n(n-1))
    # -- verified against run_tabu on jazz, where Value 0.08542 is S against S'
    # 0.08862 at F=38. The continuous-relaxation runners (PSO, DE) optimise
    # ``metric='sprime'`` and store *that*: DE on PDZ writes 0.020032, which is
    # S' at F=25 against S 0.019565. Neither is wrong, but assuming one silently
    # mislabels the other, so each row is required to match S or S' exactly and
    # the convention is recorded per method. Nothing downstream reads
    # ``stored_value`` -- every reported number is recomputed from the permutation
    # -- so this stays a consistency check on the CSV against the graph.
    d_s = (runs["stored_value"] - runs["S"]).abs()
    d_sp = (runs["stored_value"] - runs["S_prime"]).abs()
    runs["stored_metric"] = np.where(d_s < 1e-9, "S",
                                     np.where(d_sp < 1e-9, "S_prime", "neither"))
    bad = runs[runs["stored_metric"] == "neither"]
    assert bad.empty, (
        "stored Value matches neither S nor S' for "
        f"{len(bad)} runs, e.g. "
        + bad.iloc[0][["network", "method", "run", "stored_value", "S", "S_prime"]].to_dict().__str__()
    )
    conv = runs.groupby("method")["stored_metric"].agg(lambda c: "/".join(sorted(set(c))))
    print("stored Value convention per method:")
    print(conv.to_string())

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
                    min_twin_nodes_to_fix=("twin_nodes_to_fix", "min"),
                    median_twin_nodes_to_fix=("twin_nodes_to_fix", "median"),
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
