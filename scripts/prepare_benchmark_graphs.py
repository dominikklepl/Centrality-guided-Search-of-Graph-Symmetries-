#!/usr/bin/env python3
"""Prepare the four public non-brain benchmark networks, with their exact automorphisms.

The four networks
-----------------
* ``JAZZ`` (n=198, d=0.141) -- social, density-matched to the SC 15% rung, so it
  separates domain from topology.
* ``PDZ`` (n=161, d=0.016) -- biological, protein-protein interactions. Stands in for
  MacArthur et al.'s (2008) BioGRID *Mus musculus* network (n=209,
  |Aut| = 5.3481e125), which is not recoverable: BioGRID is a versioned live database.
  Cite MacArthur for the claim that biological networks are richly symmetric, not as a
  number to match.
* ``NETSCIENCE`` (n=379, d=0.013) -- collaboration; jazz's size range at a tenth the
  density and far richer symmetry, so density and symmetry vary independently.
* ``POWER`` (n=4941, d=0.0005) -- infrastructure, the extreme sparse case, and the
  validation row: BLISS must return MacArthur et al.'s published 5.1851e152.

Automorphism groups are non-trivial and exactly computable, so a pass/fail criterion
(does a method return a non-identity permutation with S' = 0?) is available alongside
the S' comparison.

Preprocessing
-------------
Drop self-loops (a constant in ``||A - PAP^T||``), take the largest connected component
(isolated nodes are interchangeable at zero structural cost), treat every edge list as
undirected, and relabel to ``0..n-1``. The relabelling passes an explicit ``nodelist``:
``nx.to_numpy_array`` follows *insertion* order, not integer labels.

Fixed points
------------
Reported in the uncapped arm only (``fp = n-2``). The exact automorphisms are
near-identity -- a single jazz twin swap has F/n = 0.990, all seven at once 0.929 -- so
both SC arms (``F <= 0.25n`` and ``F = 0``) structurally forbid every automorphism these
networks have, and the ground-truth question is unanswerable in either. S' still
normalises for fixed points, so numbers stay comparable within the arm.

Outputs
-------
``data/real/graphs/BENCH/{NAME}/{NAME}_nNodes{n}_density{permille}.p``, one pickle per
network holding ``{0: A}`` -- the ``{index: matrix}`` layout every runner expects, and
one graph type per directory so ``is_already_processed()`` keys cannot collide across
networks. The density token is per mille, not percent: the power grid is 0.05%, which
would round to ``density0``.

Also written, next to the pickles:

* ``{NAME}_automorphisms.json`` -- |Aut| (as a decimal string; the power grid's does
  not fit in a float), log10, generator count, orbit-size distribution, how many orbits
  are pendant-only, the degree profile of the orbit nodes, the twin lower bound, and
  the source SHA-256.
* ``{NAME}_generators.npy`` -- the ``(g, n)`` generator array, so the orbit-recovery
  scoring does not have to recompute the group.
* ``manifest.json`` -- one record per network: source URL, archive SHA-256, n, m,
  density, |Aut|.

Usage
-----
    python scripts/prepare_benchmark_graphs.py                 # all four
    python scripts/prepare_benchmark_graphs.py --network JAZZ POWER
    python scripts/prepare_benchmark_graphs.py --verify        # re-check what is on disk
"""

import argparse
import hashlib
import io
import json
import os
import pickle
import sys
import urllib.request
import zipfile

import networkx as nx
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.utils.automorphisms import (  # noqa: E402
    automorphism_data,
    is_automorphism,
    is_automorphism_dense,
    lower_bound_from_twins,
)

GRAPH_ROOT = "data/real/graphs/BENCH"
USER_AGENT = "Mozilla/5.0 (research; approximate graph symmetry benchmark)"

# All four come from the Netzschleuder repository, which serves a fixed archive per
# network rather than a live database -- the property BioGRID lacks. The SHA-256 of the
# downloaded archive is recorded, so a silently updated upstream is detectable.
NETWORKS = {
    "JAZZ": {"slug": "jazz_collab", "domain": "social"},
    "PDZ": {"slug": "interactome_pdz", "domain": "biological (protein interaction)"},
    "NETSCIENCE": {"slug": "netscience", "domain": "collaboration"},
    "POWER": {"slug": "power", "domain": "infrastructure"},
}

# Published |Aut| values, MacArthur, Sanchez-Garcia & Anderson (2008), Table 1. Only
# the power grid is a fixed edge list, so it is the only one that can be *asserted*;
# it is the validation case for the whole BLISS route.
PUBLISHED_LOG10_ORDER = {"POWER": 152.7145}   # log10(5.1851e152)


def netzschleuder_url(slug):
    return f"https://networks.skewed.de/net/{slug}/files/{slug}.csv.zip"


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def parse_edges_csv_zip(raw):
    """Undirected simple graph from a Netzschleuder ``*.csv.zip`` edge list."""
    G = nx.Graph()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        names = [n for n in archive.namelist() if n.endswith("edges.csv")]
        if not names:
            raise SystemExit(f"no edges.csv in archive: {archive.namelist()}")
        with archive.open(names[0]) as handle:
            for line in io.TextIOWrapper(handle, "utf-8"):
                line = line.strip()
                if not line or line.startswith("#") or line.lower().startswith("source"):
                    continue
                parts = [p.strip() for p in line.replace(",", " ").split()]
                G.add_edge(parts[0], parts[1])
    return G


def to_matrix(G):
    """Self-loop-free largest component of ``G`` as a binary matrix on ``0..n-1``."""
    G = G.copy()
    G.remove_edges_from(nx.selfloop_edges(G))
    lcc = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    lcc = nx.convert_node_labels_to_integers(lcc, ordering="sorted")
    n = lcc.number_of_nodes()
    # nodelist is not optional: to_numpy_array otherwise orders rows by insertion.
    A = nx.to_numpy_array(lcc, nodelist=range(n))
    A = ((A + A.T) > 0).astype(float)
    np.fill_diagonal(A, 0.0)
    assert np.array_equal(A, A.T)
    assert nx.is_connected(nx.from_numpy_array(A))
    return A


def out_paths(name, n, density):
    directory = os.path.join(PROJECT_ROOT, GRAPH_ROOT, name)
    permille = int(round(1000 * density))
    stem = f"{name}_nNodes{n}_density{permille}"
    return directory, {
        "graph": os.path.join(directory, f"{stem}.p"),
        "automorphisms": os.path.join(directory, f"{name}_automorphisms.json"),
        "generators": os.path.join(directory, f"{name}_generators.npy"),
    }


def prepare(name, spec):
    url = netzschleuder_url(spec["slug"])
    raw = download(url)
    sha = hashlib.sha256(raw).hexdigest()
    G = parse_edges_csv_zip(raw)
    A = to_matrix(G)
    n = A.shape[0]

    aut = automorphism_data(A, verify=True)
    log2_lb, twin_classes = lower_bound_from_twins(A)
    # An independent floor on |Aut| from a construction that uses no solver. If BLISS
    # were wrong, this is what would catch it.
    assert aut["log10_order"] >= log2_lb * np.log10(2) - 1e-6, (
        f"{name}: |Aut| = 1e{aut['log10_order']:.2f} is below the twin lower bound "
        f"1e{log2_lb * np.log10(2):.2f}")

    if name in PUBLISHED_LOG10_ORDER:
        expected = PUBLISHED_LOG10_ORDER[name]
        assert abs(aut["log10_order"] - expected) < 1e-3, (
            f"{name}: |Aut| = 1e{aut['log10_order']:.4f} against the published "
            f"1e{expected:.4f} -- the automorphism route is not validated, stop here")

    directory, paths = out_paths(name, n, aut["density"])
    os.makedirs(directory, exist_ok=True)
    with open(paths["graph"], "wb") as handle:
        pickle.dump({0: A}, handle)
    np.save(paths["generators"], aut["generators"])

    record = {
        "network": name,
        "domain": spec["domain"],
        "source_url": url,
        "source_sha256": sha,
        "raw_nodes": G.number_of_nodes(),
        "raw_edges": G.number_of_edges(),
        "n": aut["n"],
        "m": aut["m"],
        "density": aut["density"],
        # A decimal string, because 1e152 survives JSON as a float only lossily and
        # the exact order is the point of the row.
        "aut_order": str(aut["order"]),
        "log10_aut_order": aut["log10_order"],
        "n_generators": int(aut["generators"].shape[0]),
        "n_nontrivial_orbits": aut["n_nontrivial_orbits"],
        "orbit_sizes": aut["orbit_sizes"],
        "nodes_in_nontrivial_orbits": aut["nodes_in_nontrivial_orbits"],
        "pendant_only_orbits": aut["pendant_only_orbits"],
        "degrees_in_nontrivial_orbits": aut["degrees_in_nontrivial_orbits"],
        "twin_lower_bound_log2": log2_lb,
        "twin_classes": len(twin_classes),
        "published_log10_aut_order": PUBLISHED_LOG10_ORDER.get(name),
        "fixed_point_arm": "uncapped (fp = n-2)",
        "orbits": aut["orbits"].tolist(),
    }
    with open(paths["automorphisms"], "w") as handle:
        json.dump(record, handle, indent=2)

    return A, record, paths


def verify_on_disk(name):
    """Re-check a prepared network: generators are automorphisms, |Aut| unchanged."""
    directory = os.path.join(PROJECT_ROOT, GRAPH_ROOT, name)
    if not os.path.isdir(directory):
        raise SystemExit(f"{name} not prepared: {directory} missing")
    pickles = [f for f in sorted(os.listdir(directory)) if f.endswith(".p")]
    if len(pickles) != 1:
        raise SystemExit(f"{name}: expected one pickle in {directory}, found {pickles}")
    with open(os.path.join(directory, pickles[0]), "rb") as handle:
        A = pickle.load(handle)[0]
    with open(os.path.join(directory, f"{name}_automorphisms.json")) as handle:
        record = json.load(handle)
    generators = np.load(os.path.join(directory, f"{name}_generators.npy"))

    for k, perm in enumerate(generators):
        assert is_automorphism(A, perm), f"{name}: generator {k} is not an automorphism"
        assert not np.array_equal(perm, np.arange(A.shape[0])), \
            f"{name}: generator {k} is the identity"
    # The dense identity A == P A P^T is what the paper claims; check it literally on
    # one generator (and on every one where n makes it free).
    if len(generators):
        limit = len(generators) if A.shape[0] <= 500 else 1
        for perm in generators[:limit]:
            assert is_automorphism_dense(A, perm), f"{name}: dense check failed"

    fresh = automorphism_data(A, verify=False)
    assert str(fresh["order"]) == record["aut_order"], (
        f"{name}: |Aut| on disk {record['aut_order']} != recomputed {fresh['order']}")
    return record, len(generators)


def print_record(record, extra=""):
    order = f"1e{record['log10_aut_order']:.4f}" if record["log10_aut_order"] > 12 \
        else record["aut_order"]
    print(f"{record['network']:11s} n={record['n']:5d} m={record['m']:6d} "
          f"d={record['density']:.4f}  |Aut|={order:>12s}  gens={record['n_generators']:4d}  "
          f"orbits={record['n_nontrivial_orbits']:4d} "
          f"({record['nodes_in_nontrivial_orbits']:5d} nodes, "
          f"{record['pendant_only_orbits']:4d} pendant-only)  "
          f"largest={record['orbit_sizes'][:5]}{extra}")


def main():
    global GRAPH_ROOT
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", nargs="+", choices=sorted(NETWORKS),
                       default=sorted(NETWORKS),
                       help="which networks to prepare (default: all four)")
    parser.add_argument("--verify", action="store_true",
                       help="re-check what is already on disk instead of downloading")
    parser.add_argument("--out-root", default=GRAPH_ROOT,
                       help=f"output tree (default: {GRAPH_ROOT})")
    args = parser.parse_args()

    GRAPH_ROOT = args.out_root

    if args.verify:
        for name in args.network:
            record, n_gens = verify_on_disk(name)
            print_record(record, extra=f"  [{n_gens} generators re-verified]")
        return

    manifest = {}
    for name in args.network:
        _, record, paths = prepare(name, NETWORKS[name])
        manifest[name] = {k: record[k] for k in
                          ("domain", "source_url", "source_sha256", "n", "m",
                           "density", "aut_order", "log10_aut_order")}
        print_record(record, extra=f"  -> {os.path.relpath(paths['graph'], PROJECT_ROOT)}")

    manifest_path = os.path.join(PROJECT_ROOT, GRAPH_ROOT, "manifest.json")
    existing = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as handle:
            existing = json.load(handle)
    existing.update(manifest)
    with open(manifest_path, "w") as handle:
        json.dump(existing, handle, indent=2, sort_keys=True)
    print(f"wrote {os.path.relpath(manifest_path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
