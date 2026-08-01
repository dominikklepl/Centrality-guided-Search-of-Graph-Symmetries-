#!/usr/bin/env python3
"""Turn the AAL90 structural connectomes into graph pickles the runners accept.

Why this exists
---------------
Reviewers R2.4, R3 and R4.1 object that the manuscript motivates brain
connectivity but evaluates only synthetic BA/ER/LRM graphs (task card
``compute-02``). This script prepares the real half of that answer: 88
healthy-control AAL90 structural connectivity matrices, public with the dataset
of https://www.nature.com/articles/s41597-022-01596-9.

Three preprocessing steps, each forced by something concrete:

* **Zero the diagonal.** The released matrices carry 1.0 on the diagonal (a
  self-connection introduced by the normalisation). A self-loop is not part of
  the symmetry problem and would contribute a constant to ``||A - PAP^T||``.
* **Symmetrise as (A + A^T)/2.** The matrices are *not* symmetric: they are
  row-normalised, so ``A[0,1] = 0.00328`` against ``A[1,0] = 0.00258``, with a
  median ``max|A - A^T|`` of 0.47 across subjects. Every method here assumes an
  undirected graph, and the mean is the standard symmetrisation for a matrix
  whose asymmetry comes from per-row scaling rather than from directed edges.
* **Binarise by proportional threshold.** Not a modelling preference -- a hard
  requirement. ``src/annealing/sa.py`` builds its neighbour sets from
  ``A[j,i] == 1`` and scores a swap by symmetric-difference cardinality, and
  ``src/genetic_algorithm/fitness.py`` writes ``matrix2[x, y] = 1``; SA, SGSA,
  GA and SGGA cannot consume weighted input at all. Thresholding to a fixed
  density also puts the real graphs on the same axis as the synthetic ones,
  where density is a controlled factor.

Node ordering is left untouched. AAL90 interleaves the hemispheres
(index 0 = left, 1 = its right homologue, ...), which was verified from the data
rather than from the atlas label table: the homotopic permutation
``[1, 0, 3, 2, ...]`` scores S' = 0.065 at 15% density against 0.287 for random
permutations. ``scripts/hemispheric_alignment.py`` relies on that ordering.

Output layout is the one ``src/utils/experiment_utils.py`` parses -- a directory
per graph type, one pickle per (type, size, density), each holding a dict of
graph index to adjacency matrix:

    data/real/graphs/SC/SC_nNodes90_density{5,15,40}.p
    data/real/graphs/SC/subject_index.csv

so the existing ``run_*.py`` entry points need no new code path:

    SYM_TEST_DIR=data/real/graphs SOLUTIONS_DIR=solutions_real \\
    SYM_PARAMS_SUFFIX=_sprime python run_basin.py --all --graph-type SC

Usage:
    python scripts/prepare_real_graphs.py
    python scripts/prepare_real_graphs.py --densities 5 15 40 --check
"""

import argparse
import csv
import os
import pickle

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_SOURCE = "data/real/structural_connectivity_matrices"
DEFAULT_OUTPUT = "data/real/graphs/SC"
GRAPH_TYPE = "SC"
DEFAULT_DENSITIES = (5, 15, 40)


def load_subject(path):
    """One subject's connectivity matrix, symmetrised with a zeroed diagonal."""
    A = np.loadtxt(path, delimiter=",", dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"{path}: expected a square matrix, got {A.shape}")
    np.fill_diagonal(A, 0.0)
    return (A + A.T) / 2.0


def binarise(W, density):
    """Keep the strongest edges of `W` until `density` of the node pairs are used.

    The edge count is ``round(density * n(n-1)/2)``, so every subject at a given
    density has exactly the same number of edges and density is a controlled
    factor rather than a per-subject accident.

    Ties are broken by the ranking order of ``np.argsort(kind="stable")``, i.e.
    by node index, which makes the output a deterministic function of the input.
    Ties matter only among exactly-equal weights; in this dataset the weights are
    continuous and ties occur only among the zeros, well below any threshold
    used here.
    """
    n = W.shape[0]
    iu = np.triu_indices(n, k=1)
    weights = W[iu]
    n_edges = int(round(density * len(weights)))
    n_edges = max(0, min(n_edges, len(weights)))

    # Descending by weight, stable so equal weights keep index order.
    order = np.argsort(-weights, kind="stable")[:n_edges]

    A = np.zeros((n, n), dtype=float)
    A[iu[0][order], iu[1][order]] = 1.0
    A = A + A.T
    return A, n_edges


def maximum_spanning_tree(W, available):
    """Prim's algorithm on the sub-graph of `available` edges, maximising weight.

    Returns the list of ``(i, j)`` edges, or None when `available` no longer
    connects every node -- which is how the OMST loop learns it has exhausted
    the graph.
    """
    n = W.shape[0]
    in_tree = np.zeros(n, dtype=bool)
    in_tree[0] = True
    # best[j] = weight of the heaviest available edge from the tree to j,
    # parent[j] = the tree endpoint of that edge. -1 marks "not reachable yet".
    best = np.where(available[0], W[0], -np.inf)
    parent = np.zeros(n, dtype=int)

    edges = []
    for _ in range(n - 1):
        candidate = np.where(in_tree, -np.inf, best)
        node = int(np.argmax(candidate))
        if not np.isfinite(candidate[node]):
            return None  # remaining edges do not span the graph
        in_tree[node] = True
        edges.append((parent[node], node))

        better = available[node] & ~in_tree & (W[node] > best)
        best = np.where(better, W[node], best)
        parent = np.where(better, node, parent)

    return edges


def weighted_global_efficiency(W_kept):
    """Global efficiency of a weighted graph: mean of 1/d(i,j) over node pairs.

    Distance along an edge is ``1/w`` -- a strong connection is a short one --
    and ``d(i,j)`` is the shortest path under that. Computed on the *weighted*
    retained graph, not on its binarisation, because that is what the OMST
    criterion is defined on: a binary efficiency saturates near 1 after a few
    trees while the cost term is still small, so GCE keeps creeping upward and
    the chosen k runs away (measured: k = 22-32, i.e. 49-71% density, against
    the ~10-15% the criterion gives when applied as published).
    """
    from scipy.sparse.csgraph import shortest_path

    n = W_kept.shape[0]
    with np.errstate(divide="ignore"):
        distances = np.where(W_kept > 0, 1.0 / W_kept, 0.0)
    paths = shortest_path(distances, method="D", directed=False)
    inverse = np.divide(1.0, paths, out=np.zeros_like(paths),
                        where=(paths > 0) & np.isfinite(paths))
    return float(inverse.sum()) / (n * (n - 1))


def omst(W, max_trees=None, fixed_k=None):
    """Orthogonal minimum spanning trees (Dimitriadis et al.).

    Peels off successive edge-disjoint maximum spanning trees and keeps the first
    ``k`` of them, choosing ``k`` to maximise global cost-efficiency

        GCE(k) = E_global(A_k) / E_global(A_full) - cost(k),
        cost(k) = (sum of retained weights) / (sum of all weights)

    Both terms are ratios of the full graph's value, which is what makes them
    comparable: an unnormalised efficiency is in the units of the weights, and
    with these row-normalised connectomes it comes out ~4x smaller than the cost
    term, which pins k at 1 (measured).

    Two properties are why this is worth having alongside the proportional
    threshold. The first tree spans every node, so **the result is connected by
    construction** -- at 5% proportional density 19 of 88 subjects fragment and
    20 nodes end up isolated, and isolated nodes are freely permutable, which
    inflates apparent symmetry. And ``k`` is chosen per subject from the data,
    so the edge count is not an imposed parameter.

    The cost of that: subjects no longer share an edge count, so density stops
    being a controlled factor. Both filterings are therefore kept, not swapped.

    Returns ``(A, n_edges, k)``.
    """
    n = W.shape[0]
    if fixed_k is not None:
        max_trees = fixed_k
    elif max_trees is None:
        max_trees = n // 2
    total_weight = float(W[np.triu_indices(n, k=1)].sum())
    full_efficiency = weighted_global_efficiency(W)

    available = (W > 0)
    np.fill_diagonal(available, False)

    # kept carries the weights (the criterion is weighted); the binarisation
    # happens once, at the end, on whichever k wins.
    kept = np.zeros((n, n), dtype=float)
    retained = 0.0
    best_k, best_gce, best_A, best_edges = 0, -np.inf, None, 0

    for k in range(1, max_trees + 1):
        edges = maximum_spanning_tree(W, available)
        if edges is None:
            break
        for i, j in edges:
            kept[i, j] = kept[j, i] = W[i, j]
            available[i, j] = available[j, i] = False
            retained += float(W[i, j])

        # With fixed_k the criterion is not consulted at all: the caller has
        # asked for a specific edge count, typically to match a proportional
        # density, so the last tree is the answer by definition.
        if fixed_k is not None:
            if k == fixed_k:
                best_k = k
                best_A = (kept > 0).astype(float)
                best_edges = int(best_A.sum()) // 2
            continue

        gce = (weighted_global_efficiency(kept) / full_efficiency
               - retained / total_weight)
        if gce > best_gce:
            best_gce, best_k = gce, k
            best_A = (kept > 0).astype(float)
            best_edges = int(best_A.sum()) // 2

    if best_A is None:
        if fixed_k is not None:
            # A node of degree d can appear in at most d spanning trees, so the
            # graph runs out of orthogonal trees at k = min degree. On this
            # dataset S076 has a degree-15 node, which caps every density-matched
            # OMST set at k <= 15 (i.e. 33.3%); k = 18, the match for the 40%
            # proportional threshold, does not exist for that subject.
            raise ValueError(
                f"cannot extract {fixed_k} orthogonal spanning trees: the graph "
                f"has a node of degree {int((W > 0).sum(axis=1).min())}, which "
                f"is the hard ceiling on k")
        raise ValueError("OMST found no spanning tree; is the graph connected?")
    return best_A, best_edges, best_k


def graph_diagnostics(A):
    """Isolated nodes and connected components, for the run log.

    At 5% density on n=90 a subject keeps only ~200 edges, so fragmentation is
    plausible. It is a property of the graph to report, not an error: S' is
    defined on disconnected graphs, and a component structure is itself a source
    of approximate symmetry.
    """
    n = A.shape[0]
    isolated = int((A.sum(axis=1) == 0).sum())

    seen = np.zeros(n, dtype=bool)
    components = 0
    for start in range(n):
        if seen[start]:
            continue
        components += 1
        stack = [start]
        seen[start] = True
        while stack:
            node = stack.pop()
            for neighbour in np.nonzero(A[node])[0]:
                if not seen[neighbour]:
                    seen[neighbour] = True
                    stack.append(int(neighbour))
    return isolated, components


def check_graph(A, n_edges):
    """Assert the invariants every downstream method depends on."""
    assert np.array_equal(A, A.T), "adjacency matrix is not symmetric"
    assert np.all(np.diag(A) == 0), "adjacency matrix has self-loops"
    assert np.all(np.isin(A, (0.0, 1.0))), "adjacency matrix is not binary"
    assert int(A.sum()) == 2 * n_edges, (
        f"expected {n_edges} edges, found {int(A.sum()) // 2}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=DEFAULT_SOURCE,
                        help="directory of per-subject connectivity CSVs")
    parser.add_argument("--out-dir", default=DEFAULT_OUTPUT,
                        help="directory the graph pickles are written to")
    parser.add_argument("--densities", type=int, nargs="+", default=list(DEFAULT_DENSITIES),
                        help="edge densities in percent")
    parser.add_argument("--omst-k", type=int, nargs="+", default=[],
                        help="also write OMST sets at these fixed tree counts; "
                             "k trees give k*(n-1) edges, so k=7 and k=18 match "
                             "the 15%% and 40%% proportional densities on n=90 "
                             "(filename token densityOMSTk{k})")
    parser.add_argument("--omst", action="store_true",
                        help="also write an OMST-filtered set, which is "
                             "connected by construction and picks its own edge "
                             "count per subject (filename token densityOMST)")
    parser.add_argument("--check", action="store_true",
                        help="assert the output invariants (symmetric, binary, "
                             "zero diagonal, exact edge count)")
    args = parser.parse_args()

    source = os.path.join(PROJECT_ROOT, args.source)
    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    subjects = sorted(f for f in os.listdir(source) if f.endswith(".csv"))
    if not subjects:
        raise SystemExit(f"no CSV files in {source}")
    print(f"{len(subjects)} subjects in {args.source}")

    # Loaded once and reused across densities: thresholding is cheap, parsing
    # 88 dense CSVs is not.
    weighted = {}
    for index, name in enumerate(subjects):
        weighted[index] = load_subject(os.path.join(source, name))
    sizes = {W.shape[0] for W in weighted.values()}
    if len(sizes) != 1:
        raise SystemExit(f"subjects differ in size: {sorted(sizes)}")
    n = sizes.pop()
    print(f"parcellation size n = {n}")

    index_path = os.path.join(out_dir, "subject_index.csv")
    with open(index_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["graph_index", "subject_file"])
        for index, name in enumerate(subjects):
            writer.writerow([index, name])
    print(f"wrote {os.path.relpath(index_path, PROJECT_ROOT)}")

    for density in args.densities:
        graphs = {}
        isolated_total = 0
        fragmented = 0
        for index, W in weighted.items():
            A, n_edges = binarise(W, density / 100.0)
            if args.check:
                check_graph(A, n_edges)
            isolated, components = graph_diagnostics(A)
            isolated_total += isolated
            fragmented += components > 1
            graphs[index] = A

        out_path = os.path.join(out_dir, f"{GRAPH_TYPE}_nNodes{n}_density{density}.p")
        with open(out_path, "wb") as handle:
            pickle.dump(graphs, handle)

        edges = int(next(iter(graphs.values())).sum()) // 2
        print(f"density {density:>2}%: {edges} edges per subject, "
              f"{isolated_total} isolated nodes in total, "
              f"{fragmented}/{len(graphs)} subjects disconnected "
              f"-> {os.path.relpath(out_path, PROJECT_ROOT)}")

    if args.omst:
        graphs = {}
        ks, densities, fragmented = [], [], 0
        for index, W in weighted.items():
            A, n_edges, k = omst(W)
            if args.check:
                check_graph(A, n_edges)
            _, components = graph_diagnostics(A)
            fragmented += components > 1
            graphs[index] = A
            ks.append(k)
            densities.append(2.0 * n_edges / (n * (n - 1)))

        out_path = os.path.join(out_dir, f"{GRAPH_TYPE}_nNodes{n}_densityOMST.p")
        with open(out_path, "wb") as handle:
            pickle.dump(graphs, handle)

        # fragmented must be 0: the first spanning tree already touches every
        # node. Printed rather than asserted so a violation is visible with its
        # context instead of only as a traceback.
        print(f"OMST      : k = {min(ks)}-{max(ks)} trees "
              f"(median {int(np.median(ks))}), density "
              f"{100 * min(densities):.1f}-{100 * max(densities):.1f}% "
              f"(median {100 * np.median(densities):.1f}%), "
              f"{fragmented}/{len(graphs)} subjects disconnected "
              f"-> {os.path.relpath(out_path, PROJECT_ROOT)}")

    for k in args.omst_k:
        graphs = {}
        fragmented = 0
        for index, W in weighted.items():
            A, n_edges, _ = omst(W, fixed_k=k)
            if args.check:
                check_graph(A, n_edges)
            _, components = graph_diagnostics(A)
            fragmented += components > 1
            graphs[index] = A

        out_path = os.path.join(out_dir, f"{GRAPH_TYPE}_nNodes{n}_densityOMSTk{k}.p")
        with open(out_path, "wb") as handle:
            pickle.dump(graphs, handle)

        edges = int(next(iter(graphs.values())).sum()) // 2
        print(f"OMST k={k:<3}: {edges} edges per subject "
              f"({200.0 * edges / (n * (n - 1)):.1f}% density), "
              f"{fragmented}/{len(graphs)} subjects disconnected "
              f"-> {os.path.relpath(out_path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
