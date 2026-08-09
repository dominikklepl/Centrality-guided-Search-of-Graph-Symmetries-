#!/usr/bin/env python3
"""Generate a graph split -- training or test -- reproducibly from the CLI.

The V1 test set was produced outside this repository, so it could not be
regenerated, extended, or checked. This script replaces that: both splits come
from one code path, every graph's seed is a pure function of what it is, and a
manifest records the parameters and a hash of every file written.

    # the V2 test set: 28 cells x 100 samples
    python scripts/generate_graphs.py --split test --samples 100

    # a larger-graph split for the scalability question (R4.4)
    python scripts/generate_graphs.py --split test --samples 30 \
        --sizes 200 500 --lrm-sizes 200 500 --out-dir data/test_large

Every graph is connected. An approximate automorphism of a disconnected graph
is not the quantity this paper measures -- isolated nodes are interchangeable
at zero structural cost -- so each family is conditioned on connectivity by
rejection sampling. See ``sample_connected`` for the mechanisms this removes and
for why it costs the LRM nothing.

Seeds are derived per graph from ``(split, family, n, density, rewiring, i)``
rather than from ``base_seed + i``. The old convention gave every cell the same
stream -- ER n=20 d=15 sample 0 and ER n=100 d=40 sample 0 were drawn from seed
``42``, differing only through their parameters -- and nothing kept the training
and test splits from colliding. Deriving the seed from the split name makes the
two disjoint by construction, and makes ``--samples`` extensible: raising it
adds samples without disturbing the ones already generated.
"""

import argparse
import hashlib
import json
import os
import pickle
import sys

import networkx as nx

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.data.graph_sampling import (  # noqa: E402
    sample_barabasi_albert,
    sample_erdos_renyi,
    sample_lateral_random_model,
    sample_rewired_lateral_random_model,
)
from src.data.modular_mirror import sample_modular_mirror  # noqa: E402

# The generator's own version. Bump it when a change would alter the graphs a
# given command produces, so a manifest can never silently describe graphs that
# the current code would not reproduce.
#
# v4 conditions every family on connectivity; see ``sample_connected``.
# v5 reads `rewiring` as an edge count rather than a percentage of the nodes;
# see ``sample_one``. Only the LRM n=50 cells change.
# v6 adds the `MMM_swapped` family. It is purely additive -- no BA, ER or LRM
# cell changes a byte -- so a v5 manifest's hashes remain valid for the cells it
# describes.
# v7 reads `rewiring` as a percentage of the LRM's edges rather than a count of
# them; see ``sample_one``. Every LRM cell changes, BA/ER/MMM none.
GENERATOR_VERSION = 7

# How many reseeds a single graph gets before the cell is declared infeasible.
# The tightest cell is ER n=20 d=0.15, which accepts roughly 35% of draws, so
# three attempts is typical and a thousand is a bug detector rather than a
# budget: a cell that cannot produce a connected graph in 1000 tries is one
# whose parameters are below the connectivity threshold, and silently grinding
# is worse than saying so.
MAX_ATTEMPTS = 1000


def derive_seed(split, family, num_nodes, density_pct, rewiring, index, attempt=0):
    """A stable 32-bit seed for one graph.

    ``hash()`` is salted per process and unusable here. BLAKE2b over the
    identifying tuple gives a seed that depends on every dimension of the cell,
    so no two cells share a stream and the training and test splits cannot
    collide.

    ``attempt`` is the rejection-sampling counter. Attempt 0 hashes exactly the
    key the pre-connectivity generator hashed, so every graph that already
    satisfies the filter keeps its seed, its bytes and its manifest hash --
    only the rejected draws move, and only they need re-running downstream.
    """
    key = f"{split}|{family}|{num_nodes}|{density_pct}|{rewiring}|{index}"
    if attempt:
        key += f"|a{attempt}"
    digest = hashlib.blake2b(key.encode(), digest_size=4).digest()
    return int.from_bytes(digest, "big")


def adjacency_matrix(graph):
    return nx.to_numpy_array(graph)


def sample_one(family, num_nodes, density, rewiring, seed):
    """One graph of one family. The only place a sampler is called."""
    if family == "ER":
        return sample_erdos_renyi(num_nodes, density, seed=seed)
    if family == "BA":
        return sample_barabasi_albert(num_nodes, density, seed=seed)
    if family == "LRM_ER_rewired":
        if rewiring == 0:
            return sample_lateral_random_model(
                num_nodes, density, SYMMETRY_DENSITY, base_type="ER", seed=seed
            )
        # `rewiring` is a percentage of the unrewired LRM's *edges*, so the
        # label means the same amount of damage at every (n, density).
        #
        # v5 read it as a count of edges, which made the family useless: k=1..3
        # leaves the planted half-swap at D = 8k, i.e. S' = 0.0008/0.0016/0.0024
        # at n=100, and six of the nine reported methods hit that value exactly.
        # An axis every method solves optimally ranks nothing. Measured against
        # V1's stored test graphs (2026-08-09, plain TS at the adopted V2
        # parameters), V1's rew1/2/3 sit at roughly 10/20/30 percent of the
        # edges -- 23x to 75x harder in S' than v5's rew1/2/3 -- which is where
        # this grid comes from and what makes the LRM cells comparable to the
        # published V1 numbers again.
        #
        # `m` comes from the unrewired LRM at the same seed. The sampler reseeds
        # the global RNG on entry, so drawing it twice is deterministic and the
        # rewired draw is unchanged by the extra call.
        base = sample_lateral_random_model(
            num_nodes, density, SYMMETRY_DENSITY, base_type="ER", seed=seed
        )
        k = max(1, round(rewiring / 100 * base.number_of_edges()))
        return sample_rewired_lateral_random_model(
            num_nodes, density, SYMMETRY_DENSITY, k, base_type="ER", seed=seed
        )
    if family == "MMM_swapped":
        # The `rewiring` slot carries this family's own perturbation axis: a
        # count of degree-preserving double-edge swaps. It is not the LRM's
        # rewiring and the two are not comparable at equal k -- a swap breaks a
        # mirrored pair without changing any degree, which is the whole point of
        # the family (see `src/data/modular_mirror`).
        A, _sigma = sample_modular_mirror(
            num_nodes, num_modules=MMM_MODULES, mean_density=density,
            lateral_density=MMM_LATERAL_DENSITY,
            perturbations=int(rewiring), seed=seed,
        )
        # The planted half-swap is a pure function of `num_nodes`
        # (`np.roll(arange(n), n//2)`), so nothing is lost by discarding it here
        # -- the analysis reconstructs it rather than the split carrying it.
        return nx.from_numpy_array(A)
    raise ValueError(f"unknown family: {family}")


def sample_connected(split, family, num_nodes, density, rewiring, index):
    """One graph, redrawn until it is connected. Returns ``(graph, attempts)``.

    Every split is conditioned on connectivity, because an approximate
    automorphism of a disconnected graph is not the quantity this paper
    measures: an isolated node is interchangeable with any other isolated node
    at zero structural cost, so it hands the search free symmetry that says
    nothing about the graph's actual structure.

    This was not a V2 regression. The V1 test set carried the same population --
    81 of 1092 graphs disconnected, 7.4%, against V2's 8.5% before this filter,
    in the same cells and from the same two mechanisms. The published numbers
    were computed over it, so the response letter has to state the change rather
    than let a quiet rate difference stand in for it.

    The two mechanisms, both generator-correct (``src/data/graph_sampling.py``):

    * ER at n=20, d=0.15 sits essentially *on* the connectivity threshold
      ``ln(20)/20 = 0.1498``, so isolated nodes are the expected behaviour.
    * LRM builds its base on ``n/2`` nodes, so its d=0.15 cells are ER(25, 0.15)
      against a threshold of ``ln(25)/25 = 0.129`` -- barely above it. Far more
      rarely, LRM's lateral layer adds no edge at all (``0.85^(n/2)``) and the
      two halves stay separate.

    Conditioning costs the LRM nothing by design. The half-swap
    ``sigma(i) = i + n/2`` is an automorphism of *every* LRM, connected or not,
    with lateral edges or without: a lateral edge ``(i, i+n/2)`` maps onto
    itself. Verified directly -- S' = 0 under the half-swap for all 200 rew0
    test graphs. So the perfect rew0 symmetry the model is built around survives
    the filter untouched; what the filter removes is only the free symmetry of
    isolated nodes.

    BA needs no rejection (``m >= 1`` is connected by construction) but goes
    through the same check anyway, so the guarantee is a property of the
    generator rather than of a family-by-family argument.

    Connectivity is tested on the *final* graph, after rewiring -- rewiring
    removes an edge and adds a non-edge, so it can disconnect a base that was
    connected when it was built.
    """
    density_pct = int(round(density * 100))
    rew_key = rewiring if rewiring is not None else 0
    for attempt in range(MAX_ATTEMPTS):
        seed = derive_seed(split, family, num_nodes, density_pct,
                           rew_key, index, attempt)
        G = sample_one(family, num_nodes, density, rewiring, seed)
        if nx.is_connected(G):
            return G, attempt
    raise SystemExit(
        f"no connected graph for {family} n={num_nodes} d={density} "
        f"rew={rewiring} sample {index} in {MAX_ATTEMPTS} draws -- these "
        "parameters are below the family's connectivity threshold"
    )


# The LRM's density parameter is the density of the *base graph* -- each of the
# two n/2-node halves -- not of the assembled graph, which lands near half the
# figure. That is the convention both the V1 training set and the V1 test set
# used, so it is kept; ER and BA densities are whole-graph densities. The
# manuscript has to state the difference rather than the filenames implying it
# away.
SYMMETRY_DENSITY = 0.15

# The MMM's own two structural constants. `mean_density` follows the same
# base-graph convention as the LRM's, so the two families are comparable at the
# same nominal density, but the lateral density does *not*: at 0.15 the two
# halves are joined by ~n/13 edges and the modular base's own sparsity pushes a
# large fraction of draws to disconnected, where the LRM's ER base is dense
# enough to survive it. 0.85 is the value every probe in this line of work used
# (`scripts/probe_guidance_sweep.py`), so keeping it is also what makes the
# adopted split comparable to the evidence that motivated it. Lateral edges map
# onto themselves under the half-swap, so their number is free with respect to
# the planted symmetry either way.
MMM_LATERAL_DENSITY = 0.85

# Four modules is what the mechanism probe used, and it is the setting the
# family is designed around: guidance narrows the candidate set from n to about
# n/c, so c controls how much work is left for the search after the centralities
# have spoken. It is a constant rather than a swept axis because the perturbation
# count is already the difficulty axis and two of them would multiply the grid.
MMM_MODULES = 4


def cells(cfg):
    """Every (family, n, density, rewiring, filename) the split contains."""
    for family in ("ER", "BA"):
        for n in cfg.sizes:
            for d in cfg.densities:
                pct = int(round(d * 100))
                yield family, n, d, None, f"{family}_nNodes{n}_density{pct}.p"
    for n in cfg.lrm_sizes:
        if n % 2 != 0:
            print(f"  skipping LRM n={n}: the model needs an even node count")
            continue
        for d in cfg.densities:
            for rew in cfg.rewirings:
                pct = int(round(d * 100))
                yield ("LRM_ER_rewired", n, d, rew,
                       f"LRM_ER_nNodes{n}_density{pct}_rew{rew}.p")
    for n in cfg.mmm_sizes:
        if n % 2 != 0:
            print(f"  skipping MMM n={n}: the mirror needs an even node count")
            continue
        for d in cfg.densities:
            for k in cfg.perturbations:
                pct = int(round(d * 100))
                yield ("MMM_swapped", n, d, k,
                       f"MMM_nNodes{n}_density{pct}_pert{k}.p")


def build(cfg):
    out_root = os.path.join(PROJECT_ROOT, cfg.out_dir)
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "split": cfg.split,
        "samples": cfg.samples,
        "sizes": cfg.sizes,
        "lrm_sizes": cfg.lrm_sizes,
        "densities": cfg.densities,
        "rewirings": cfg.rewirings,
        "mmm_sizes": cfg.mmm_sizes,
        "perturbations": cfg.perturbations,
        "mmm_modules": MMM_MODULES,
        "mmm_lateral_density": MMM_LATERAL_DENSITY,
        "symmetry_density": SYMMETRY_DENSITY,
        "connected_only": True,
        "files": {},
    }

    total = 0
    redrawn = 0
    for family, n, d, rew, fname in cells(cfg):
        graphs = {}
        cell_redrawn = 0
        for i in range(cfg.samples):
            G, attempts = sample_connected(cfg.split, family, n, d, rew, i)
            cell_redrawn += attempts > 0
            graphs[i] = adjacency_matrix(G)
        redrawn += cell_redrawn

        path = os.path.join(out_root, family, fname)
        if os.path.exists(path) and not cfg.overwrite:
            raise SystemExit(
                f"refusing to overwrite {path} -- pass --overwrite if that is "
                "what you mean. Existing results reference these graphs by "
                "index, so replacing a file invalidates them."
            )
        os.makedirs(os.path.dirname(path), exist_ok=True)
        blob = pickle.dumps(graphs)
        with open(path, "wb") as f:
            f.write(blob)

        rel = os.path.relpath(path, PROJECT_ROOT)
        manifest["files"][rel] = {
            "sha256": hashlib.sha256(blob).hexdigest(),
            # `rewiring` is the family's own difficulty axis: rewired edges for
            # the LRM, double-edge swaps for the MMM, absent for BA and ER.
            "n": n, "density": d, "rewiring": rew, "samples": len(graphs),
            "redrawn_for_connectivity": cell_redrawn,
        }
        total += len(graphs)
        note = f", {cell_redrawn} redrawn" if cell_redrawn else ""
        print(f"  {rel}  ({len(graphs)} graphs{note})")

    # Files the split no longer contains. The V2 recomposition drops LRM rew0
    # and rew2 from training, and leaving them on disk would not be inert:
    # `hyperopt_common.load_graphs()` walks `data/training/` rather than reading
    # the manifest, so a stale cell silently rejoins the tuning corpus and the
    # searches would be tuned against a grid nobody chose. The manifest is the
    # definition of the split, so anything under `out_root` that it does not
    # list is removed -- but only under --overwrite, which is already the flag
    # that says "replacing these graphs is what I mean".
    stale = []
    for root, _dirs, files in os.walk(out_root):
        for name in files:
            if not name.endswith(".p"):
                continue
            rel = os.path.relpath(os.path.join(root, name), PROJECT_ROOT)
            if rel not in manifest["files"]:
                stale.append(rel)
    if stale and not cfg.overwrite:
        print(f"\n{len(stale)} files are not in this split and were left in "
              f"place (pass --overwrite to remove them):")
        for rel in sorted(stale):
            print(f"  stale: {rel}")
    for rel in sorted(stale) if cfg.overwrite else []:
        os.remove(os.path.join(PROJECT_ROOT, rel))
        print(f"  removed (not in this split): {rel}")

    mpath = os.path.join(out_root, "manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(f"\n{total} graphs in {len(manifest['files'])} cells -> {cfg.out_dir}")
    print(f"{redrawn} redrawn for connectivity "
          f"({100.0 * redrawn / total:.1f}%); the rest keep their v3 bytes")
    print(f"manifest: {os.path.relpath(mpath, PROJECT_ROOT)}")


def verify(cfg):
    """Regenerate in memory and compare against the manifest's hashes.

    The check that makes the split reproducible rather than merely reproducible
    in principle: it fails if the current code would not produce the graphs the
    manifest describes.
    """
    out_root = os.path.join(PROJECT_ROOT, cfg.out_dir)
    with open(os.path.join(out_root, "manifest.json")) as f:
        manifest = json.load(f)

    if manifest.get("generator_version") != GENERATOR_VERSION:
        print(f"manifest was written by generator v{manifest.get('generator_version')}, "
              f"this is v{GENERATOR_VERSION}")

    saved = dict(cfg.__dict__)
    for k in ("samples", "sizes", "lrm_sizes", "densities", "rewirings", "split"):
        setattr(cfg, k, manifest[k])
    # A v5 manifest predates the MMM and records no such cells. Default them
    # empty rather than failing, so `--verify` still checks what the manifest
    # does describe instead of refusing to run against it.
    for k in ("mmm_sizes", "perturbations"):
        setattr(cfg, k, manifest.get(k, []))

    bad = 0
    for family, n, d, rew, fname in cells(cfg):
        rel = os.path.relpath(
            os.path.join(out_root, family, fname), PROJECT_ROOT)
        if rel not in manifest["files"]:
            print(f"  MISSING from manifest: {rel}")
            bad += 1
            continue
        graphs = {}
        for i in range(manifest["samples"]):
            G, _ = sample_connected(manifest["split"], family, n, d, rew, i)
            graphs[i] = adjacency_matrix(G)
        digest = hashlib.sha256(pickle.dumps(graphs)).hexdigest()
        if digest != manifest["files"][rel]["sha256"]:
            print(f"  MISMATCH: {rel}")
            bad += 1

    cfg.__dict__.update(saved)
    print("verify: OK" if not bad else f"verify: {bad} file(s) do not match")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", help="names the seed namespace; "
                    "two splits with different names never share a graph")
    ap.add_argument("--samples", type=int, default=100,
                    help="graphs per cell (default 100)")
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 50, 100])
    ap.add_argument("--lrm-sizes", type=int, nargs="+", default=[50, 100])
    ap.add_argument("--densities", type=float, nargs="+", default=[0.15, 0.4])
    ap.add_argument("--rewirings", type=int, nargs="+", default=[0, 10, 20, 30],
                    help="LRM: percentage of the LRM's edges to rewire; "
                         "0 is the unrewired LRM")
    ap.add_argument("--mmm-sizes", type=int, nargs="+", default=[50, 100],
                    help="MMM sizes; pass none to leave the family out")
    ap.add_argument("--perturbations", type=int, nargs="+", default=[0, 4, 8, 16],
                    help="MMM: number of degree-preserving double-edge swaps; "
                         "0 is the exactly symmetric mirror")
    ap.add_argument("--out-dir", default=None,
                    help="default: data/{split}")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="regenerate in memory and check against the manifest")
    cfg = ap.parse_args()
    if cfg.out_dir is None:
        cfg.out_dir = os.path.join("data", cfg.split)

    if cfg.verify:
        raise SystemExit(verify(cfg))
    build(cfg)


if __name__ == "__main__":
    main()
