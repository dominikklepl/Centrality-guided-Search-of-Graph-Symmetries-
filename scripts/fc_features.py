#!/usr/bin/env python3
"""Build the per-subject feature table for the FC sex-classification analysis.

Pre-registered in ``docs/prereg_fc_sex.md``; the blocks here are exactly the ones
that file defines, and ``--manifest`` writes the audit trail that says which
column belongs to which block. ``scripts/fc_sex_prediction.py`` consumes the
outputs and never computes a feature of its own.

Blocks
------
=====  ===  ==============================================================
Block    p  Contents
=====  ===  ==============================================================
C0       3  age, fd_mean, tsnr_median
C1       7  C0 + mean/sd/skew/kurtosis of the 4005 Fisher-z edges
T      ~32  per density: clustering, transitivity, characteristic path
            length, global efficiency, degree variance, assortativity,
            Louvain Q, mst_forced_fraction
H        4  S'(pi_LR) per density -- the hemispheric cost, no search needed
S      ~136 the reduced search features, 4 densities x 2 arms x 2 methods
N      360  per density x node, restart-fraction of homotopic mapping
E     4005  Fisher-z FC edges, the published-standard sex classifier
=====  ===  ==============================================================

C1, not C0, is the baseline: global FC is a known sex correlate *and* it decides
which edges survive a fixed-density threshold. T is confirmatory rather than a
sensitivity, because every symmetry metric is a function of the same binarised
graph whose clustering and modularity already predict sex in the literature.

Blocks S and N come from ``results/hcp_fc{,_fp0}_runs.csv`` and
``results/hcp_fc{,_fp0}_node_agreement_subject.csv``
(``scripts/hemispheric_alignment.py``). They are **skipped with a warning** when
those files are absent, so the confound and topology blocks can be built and
checked while the cluster searches are still running.

Outputs (under ``--out-dir``, default ``results``):

    fc_sex_symmetry_features_subject.csv   every block except E, one row/subject
    fc_sex_symmetry_features_edges.npy     (n_subjects, 4005) float32 Fisher-z
    fc_sex_symmetry_features_edges_index.csv   graph_index, sub_id per row
    fc_sex_symmetry_features_edges_columns.csv edge i,j and the AAL labels
    fc_sex_symmetry_feature_manifest.csv   column -> block, density, source

Usage:
    python scripts/fc_features.py --limit 40      # smoke
    python scripts/fc_features.py
"""

import argparse
import csv
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import hyperopt_common as hc  # noqa: E402
from prepare_hcp_graphs import N_ROI, load_subject  # noqa: E402
from prepare_real_graphs import binarise  # noqa: E402
from src.data.aal90_labels import AAL90_LABELS, homotopic_permutation  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402

HCP_DIR = "data/real/hcp"
GRAPHS_DIR = "data/real/graphs/FC"
DENSITIES = (5, 10, 15, 40)
PREFIX = "fc_sex_symmetry"

#: (results prefix, arm label) for the two fixed-point arms. The arms are kept
#: as separate feature columns and are never averaged together: under fp=0 the
#: homologue-rate support differs structurally, because 22 nodes can be
#: self-mapped in the other arm.
ARMS = (("hcp_fc", "cap"), ("hcp_fc_fp0", "fp0"))

#: The pre-declared primary configuration of block N. The other three
#: method x arm combinations are sensitivity runs, not extra columns.
N_BLOCK_METHOD = "tabu_hybrid"
N_BLOCK_ARM = "fp0"

#: Per-restart quantities reduced per (subject, density, arm, method).
#: sprime_median is primary: min-of-5 is a biased order statistic whose bias
#: depends on the subject's landscape, so it measures search luck as much as
#: structure. sprime_sd is the only feature carrying landscape ruggedness.
SEARCH_REDUCTIONS = ("sprime_median", "sprime_best", "sprime_sd",
                     "sprime_ratio_best", "fixed_points_mean",
                     "homologue_rate", "cross_hemisphere_rate",
                     "involution_rate", "cayley_norm")


# --------------------------------------------------------------------------
# Blocks C1 and E -- the edge features
# --------------------------------------------------------------------------


def fisher_z(r):
    """Fisher's z, guarded against |r| = 1 (which the diagonal would give)."""
    r = np.clip(r, -0.999999, 0.999999)
    return np.arctanh(r)


def edge_features(sub_id, source):
    """(z_edges, C1 summary) for one subject.

    The correlation matrix is recomputed from the parquet rather than read back
    from a cache, so the edge features and the graphs cannot drift apart: both
    call ``prepare_hcp_graphs.load_subject``, which is also where the L/R
    interleave is asserted.
    """
    path = os.path.join(source, sub_id, "aal116_01.parquet")
    _, C = load_subject(path)
    iu = np.triu_indices(N_ROI, k=1)
    z = fisher_z(C[iu])

    from scipy.stats import kurtosis, skew
    summary = {
        "edge_z_mean": float(np.mean(z)),
        "edge_z_sd": float(np.std(z, ddof=1)),
        "edge_z_skew": float(skew(z)),
        "edge_z_kurtosis": float(kurtosis(z)),
    }
    return z.astype(np.float32), summary


# --------------------------------------------------------------------------
# Block T -- topology of the binarised graph
# --------------------------------------------------------------------------


def topology_features(A):
    """The eight graph-theoretic features of block T, on one binary graph.

    Every one of them is a property of the *same* graph the symmetry search ran
    on. That is the point: without T in the baseline, "hemispheric symmetry
    predicts sex" cannot be distinguished from "network integration predicts
    sex".

    Louvain is seeded (``seed=0``) so the modularity column is a deterministic
    function of the graph -- an unseeded community detection would put a
    per-subject random effect into a feature and inflate its apparent noise.
    """
    import networkx as nx
    from networkx.algorithms.community import louvain_communities, modularity

    G = nx.from_numpy_array(A)
    degrees = np.asarray([d for _, d in G.degree()], dtype=float)
    communities = louvain_communities(G, seed=0)

    # The graphs are connected by construction (MST-seeded), so the path length
    # is finite; asserted rather than silently returning inf.
    assert nx.is_connected(G), "graph is disconnected; the MST seed failed"

    return {
        "clustering": float(nx.average_clustering(G)),
        "transitivity": float(nx.transitivity(G)),
        "path_length": float(nx.average_shortest_path_length(G)),
        "global_efficiency": float(nx.global_efficiency(G)),
        "degree_variance": float(degrees.var(ddof=1)),
        "assortativity": float(nx.degree_assortativity_coefficient(G)),
        "modularity": float(modularity(G, communities)),
        "n_communities": float(len(communities)),
    }


def mst_forced_fraction(W, A, density):
    """Fraction of an MST-seeded graph's edges the plain threshold would not keep.

    At 5% the spanning tree is 89 of ~200 edges, but only ~16 are *forced in* --
    the top-200 |r| edges nearly contain a tree already. This column is what
    makes that per-subject rather than an assumption, and it is why densities are
    never pooled in one interpretation.
    """
    plain, n_edges = binarise(W, density / 100.0, connect=False)
    forced = int((A > plain).sum()) // 2
    return forced / n_edges if n_edges else float("nan")


# --------------------------------------------------------------------------
# Per-subject worker
# --------------------------------------------------------------------------


def subject_features(sub_id, source, graphs_dir_graphs, lr_matrix):
    """Blocks C1(edge part), T, H and E for one subject."""
    z, row = edge_features(sub_id, source)

    path = os.path.join(PROJECT_ROOT, HCP_DIR, sub_id, "aal116_01.parquet")
    W, _ = load_subject(path)

    for density in DENSITIES:
        A = graphs_dir_graphs[density]
        for name, value in topology_features(A).items():
            row[f"{name}_d{density}"] = value
        row[f"mst_forced_fraction_d{density}"] = mst_forced_fraction(W, A, density)
        # Block H: the hemispheric cost itself, which needs no search at all and
        # is therefore the cheapest possible symmetry feature.
        row[f"S_prime_LR_d{density}"] = hc.symmetry_metrics(A, lr_matrix)["S_prime"]

    return z, row


def _worker(payload):
    sub_id, graphs = payload
    lr_matrix = hc.perm_to_matrix(homotopic_permutation(N_ROI), N_ROI)
    return sub_id, subject_features(sub_id, os.path.join(PROJECT_ROOT, HCP_DIR),
                                    graphs, lr_matrix)


# --------------------------------------------------------------------------
# Blocks S and N -- from the scored search results
# --------------------------------------------------------------------------


def load_search_features(results_dir, subject_ids):
    """Block S, from ``{prefix}_runs.csv`` for both fixed-point arms.

    Returns ``(features, manifest_rows, missing)`` where features is
    ``{sub_id: {column: value}}``. The per-restart rows are reduced exactly as
    the pre-registration states; ``fixed_points_mean`` is emitted for the capped
    arm only, since it is identically zero in the other and
    ``VarianceThreshold`` would drop it anyway.
    """
    features = defaultdict(dict)
    manifest, missing = [], []

    for prefix, arm in ARMS:
        path = os.path.join(results_dir, f"{prefix}_runs.csv")
        if not os.path.exists(path):
            missing.append(os.path.relpath(path, PROJECT_ROOT))
            continue

        # (method, density, subject) -> list of restart records
        grouped = defaultdict(list)
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                if row["method"] == "hemispheric_LR":
                    continue
                key = (row["method"], row["density"], int(row["subject_index"]))
                grouped[key].append(row)

        for (method, density, index), restarts in grouped.items():
            if index >= len(subject_ids):
                continue
            sub_id = subject_ids[index]
            sprime = np.asarray([float(r["S_prime"]) for r in restarts])
            ratio = np.asarray([float(r["S_prime_ratio"]) for r in restarts])
            tag = f"{method}_{arm}_d{int(density)}"
            values = {
                "sprime_median": float(np.median(sprime)),
                "sprime_best": float(sprime.min()),
                "sprime_sd": float(sprime.std(ddof=1)) if len(sprime) > 1 else 0.0,
                "sprime_ratio_best": float(np.nanmin(ratio)),
                "homologue_rate": float(np.mean([float(r["homologue_rate"])
                                                 for r in restarts])),
                "cross_hemisphere_rate": float(np.mean(
                    [float(r["cross_hemisphere_rate"]) for r in restarts])),
                "involution_rate": float(np.mean([float(r["involution_rate"])
                                                  for r in restarts])),
                "cayley_norm": float(np.mean([float(r["cayley_distance_norm"])
                                              for r in restarts])),
            }
            if arm == "cap":
                values["fixed_points_mean"] = float(np.mean(
                    [float(r["fixed_points"]) for r in restarts]))
            for name, value in values.items():
                column = f"{name}_{tag}"
                features[sub_id][column] = value
                manifest.append({"column": column,
                                 "block": "S_align" if name in (
                                     "homologue_rate", "cross_hemisphere_rate",
                                     "involution_rate", "cayley_norm")
                                 else "S_cost",
                                 "density": int(density), "arm": arm,
                                 "method": method,
                                 "source": os.path.basename(path)})
    return features, manifest, missing


def load_node_features(results_dir, subject_ids):
    """Block N: per (density, node) restart-fraction of homotopic mapping.

    Only the pre-declared primary configuration (``tabu_hybrid``, fp = 0) enters
    the feature table. The other three method x arm combinations are sensitivity
    runs of the *same* block, run by re-invoking this with different constants,
    not extra columns -- 360 columns is already p/n = 0.34.
    """
    prefix = dict((arm, name) for name, arm in ARMS)[N_BLOCK_ARM]
    path = os.path.join(results_dir, f"{prefix}_node_agreement_subject.csv")
    if not os.path.exists(path):
        return {}, [], [os.path.relpath(path, PROJECT_ROOT)]

    features = defaultdict(dict)
    manifest = []
    seen = set()
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] != N_BLOCK_METHOD:
                continue
            index = int(row["subject_index"])
            if index >= len(subject_ids):
                continue
            density, node = int(row["density"]), int(row["node"])
            column = f"homotopic_d{density}_node{node:02d}"
            features[subject_ids[index]][column] = float(row["agree_fraction"])
            if column not in seen:
                seen.add(column)
                manifest.append({"column": column, "block": "N",
                                 "density": density, "arm": N_BLOCK_ARM,
                                 "method": N_BLOCK_METHOD,
                                 "label": AAL90_LABELS[node],
                                 "source": os.path.basename(path)})
    return features, manifest, []


# --------------------------------------------------------------------------


def load_covariates(graphs_dir):
    """``subject_covariates.csv`` as an ordered list of row dicts."""
    path = os.path.join(graphs_dir, "subject_covariates.csv")
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return sorted(rows, key=lambda row: int(row["graph_index"]))


def block_of(column):
    """Which pre-registered block a computed column belongs to."""
    if column in ("age", "fd_mean", "tsnr_median"):
        return "C0"
    if column.startswith("edge_z_"):
        return "C1"
    if column.startswith("S_prime_LR_"):
        return "H"
    return "T"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hcp-dir", default=HCP_DIR)
    parser.add_argument("--graphs-dir", default=GRAPHS_DIR)
    parser.add_argument("--results-dir", default="results",
                        help="where the scored search CSVs live (blocks S and N)")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--limit", type=int, default=None,
                        help="first N subjects only, for a smoke run")
    parser.add_argument("--no-parallel", action="store_true")
    args = parser.parse_args()

    graphs_dir = os.path.join(PROJECT_ROOT, args.graphs_dir)
    results_dir = os.path.join(PROJECT_ROOT, args.results_dir)
    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    covariates = load_covariates(graphs_dir)
    if args.limit is not None:
        covariates = covariates[:args.limit]
    subject_ids = [row["sub_id"] for row in covariates]
    print(f"{len(subject_ids)} subjects")

    graphs = {}
    for density in DENSITIES:
        path = os.path.join(graphs_dir, f"FC_nNodes{N_ROI}_density{density}.p")
        with open(path, "rb") as handle:
            graphs[density] = pickle.load(handle)

    payloads = [(row["sub_id"],
                 {d: graphs[d][int(row["graph_index"])] for d in DENSITIES})
                for row in covariates]

    if args.no_parallel or len(payloads) == 1:
        produced = [_worker(p) for p in payloads]
    else:
        import multiprocessing
        cores = available_cores(reserve=1)
        print(f"computing blocks C1/T/H/E on {cores} cores")
        with multiprocessing.Pool(processes=cores) as pool:
            produced = pool.map(_worker, payloads)

    computed = {sub_id: row for sub_id, (_, row) in produced}
    edges = {sub_id: z for sub_id, (z, _) in produced}

    search, search_manifest, missing_s = load_search_features(results_dir, subject_ids)
    nodes, node_manifest, missing_n = load_node_features(results_dir, subject_ids)
    for path in missing_s + missing_n:
        print(f"warning: {path} absent -- block "
              f"{'S' if path in missing_s else 'N'} skipped. The cluster searches "
              "have to finish and be scored before the confirmatory run.")

    # ---- the subject table -------------------------------------------------
    computed_columns = sorted({c for row in computed.values() for c in row})
    search_columns = sorted({c for row in search.values() for c in row})
    node_columns = sorted({c for row in nodes.values() for c in row})
    fields = (["graph_index", "sub_id", "sex", "qc_pass", "age", "fd_mean",
               "tsnr_median", "mean_abs_r"]
              + computed_columns + search_columns + node_columns)

    table_path = os.path.join(out_dir, f"{PREFIX}_features_subject.csv")
    with open(table_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        for row in covariates:
            sub_id = row["sub_id"]
            record = {"graph_index": row["graph_index"], "sub_id": sub_id,
                      "sex": row["sex"], "qc_pass": row["qc_pass"],
                      "age": row["age"], "fd_mean": row["fd_mean"],
                      "tsnr_median": row["tsnr_median"],
                      "mean_abs_r": row["mean_abs_r"]}
            record.update(computed[sub_id])
            record.update(search.get(sub_id, {}))
            record.update(nodes.get(sub_id, {}))
            writer.writerow(record)
    print(f"wrote {os.path.relpath(table_path, PROJECT_ROOT)} "
          f"({len(covariates)} rows x {len(fields)} columns)")

    # ---- block E, as an array ----------------------------------------------
    # A 1046 x 4005 CSV is not a deliverable; the npy plus its two index files
    # is, and it round-trips exactly.
    matrix = np.vstack([edges[sub_id] for sub_id in subject_ids])
    np.save(os.path.join(out_dir, f"{PREFIX}_features_edges.npy"), matrix)
    with open(os.path.join(out_dir, f"{PREFIX}_features_edges_index.csv"),
              "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "graph_index", "sub_id"])
        for position, row in enumerate(covariates):
            writer.writerow([position, row["graph_index"], row["sub_id"]])
    iu = np.triu_indices(N_ROI, k=1)
    with open(os.path.join(out_dir, f"{PREFIX}_features_edges_columns.csv"),
              "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["column", "i", "j", "label_i", "label_j"])
        for position, (i, j) in enumerate(zip(iu[0], iu[1])):
            writer.writerow([position, int(i), int(j),
                             AAL90_LABELS[i], AAL90_LABELS[j]])
    print(f"wrote {PREFIX}_features_edges.npy {matrix.shape} "
          f"({matrix.nbytes / 1e6:.0f} MB) + index and column files")

    # ---- the manifest ------------------------------------------------------
    manifest_path = os.path.join(out_dir, f"{PREFIX}_feature_manifest.csv")
    with open(manifest_path, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["column", "block", "density", "arm", "method",
                                "label", "source"], restval="")
        writer.writeheader()
        for column in ("age", "fd_mean", "tsnr_median"):
            writer.writerow({"column": column, "block": "C0",
                             "source": "subject_covariates.csv"})
        for column in computed_columns:
            density = column.rsplit("_d", 1)[-1] if "_d" in column else ""
            writer.writerow({"column": column, "block": block_of(column),
                             "density": density if density.isdigit() else "",
                             "source": "fc_features.py"})
        for row in search_manifest + node_manifest:
            writer.writerow(row)
        writer.writerow({"column": "edge_z_*", "block": "E",
                         "source": f"{PREFIX}_features_edges.npy"})
    print(f"wrote {os.path.relpath(manifest_path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
