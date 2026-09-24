#!/usr/bin/env python3
"""How far from the contralateral homologue does the found permutation land?

``homologue_rate`` is binary: it scores "mapped to the homologue's neighbour" the same
as "swapped with the region next door in its own hemisphere". On SC the solutions are
homotopic only in the middle of the density ladder, so outside that band the binary
rate carries no information.

The graded index measures the distance from the homologue, normalised by the
node's *own* distance to it -- i.e. anchored on doing nothing:

    prox(i) = 1 - D[sigma(i), pi_LR(i)] / D[i, pi_LR(i)]

The homologue itself scores 1; leaving i where it is scores exactly 0; an image
landing farther from the homologue than i itself scores negative. No hemisphere rule
is bolted on: D carries it.

Not the chance distance ``mean_j D[j, pi_LR(i)]``: under that normaliser the identity
scores 0.266 against 0.000 for a random permutation, because a region sits closer to
its own mirror than an average region does, so every fixed point reads as a
two-thirds-of-the-way near miss -- QSA on SC at d=0.40 (F=86 of 90) scored 0.263, the
identity's value, against 0.44-0.62 for genuinely mirroring methods.

Two reference frames
--------------------
``--distance spatial`` (default) uses MNI centroid distance from
``src/data/aal90_atlas.csv``, independent of the connectomes being scored. Hop distance
on the group-consensus graph is derived from the same edges whose symmetry is the
result, so a graded index built on it can be inflated by the structure it characterises;
``--distance hops`` is the sensitivity arm.

A categorical axis runs beside the distance: does the image land in the same Yeo-7
network as the homologue. It carries the same identity bias -- 97.8% of AAL90 regions
share a Yeo-7 network with their own homologue, so freezing a node scores it as a
near-perfect near miss. ``same_network_rate`` is therefore reported beside
``same_network_excess``, its value minus what the identity would have scored on the
same node: 0 for a frozen node, positive only where the search moved a region into its
homologue's system, and the column to compare methods on.

Ties
----
S' ties are common and consequential -- distinct restarts reach byte-identical S'
with homologue rates 0.47 and 0.01. ``hemispheric_alignment.py`` keeps the *first*
best restart (strict ``<`` in file order) and this script reproduces that rule
exactly, because a ``sort_values().groupby().first()`` re-derivation does not (pandas'
default sort is not stable) and silently shifts every conditioned median. For the same
reason a solution is only a win over pi_LR when it beats it by more than ``TOL``:
a bare ``<`` on floats converts exact ties into wins.

Usage
-----
    uv run python scripts/lr_proximity.py
    uv run python scripts/lr_proximity.py --distance hops --solutions-dir solutions_real_v2
"""

import argparse
import csv
import os
import pickle
import re
import sys
from collections import defaultdict

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.data.aal90_atlas import (mni_distance, same_network, is_cortical, lobes,
                                  load_atlas, yeo_networks)  # noqa: E402
from src.data.aal90_labels import homotopic_permutation  # noqa: E402

#: An S' difference below this is a tie, not a win. S' values that agree to every
#: printed digit still differ in the last bits when computed by two code paths.
TOL = 1e-12

#: Share of subjects that must have an edge for it to enter the consensus graph the
#: ``hops`` reference frame is built on.
CONSENSUS = 0.5

PERM_RE = re.compile(r"_permutations_.*nNodes(\d+)_density(\d+|OMSTk?\d*)_sim(\d+)\.csv$")

FIELDS = ["method", "density", "subject", "S_prime", "S_prime_LR", "outcome",
          "homologue_rate", "cross_hemisphere_rate",
          "prox", "prox_nonhomologous", "same_network_rate",
          "same_network_rate_nonhomologous", "same_network_rate_cortical",
          "same_network_excess", "same_network_excess_nonhomologous"]

#: The per-node companion file. The row above is a subject; this one is a region,
#: averaged over subjects at the same (method, density). It exists because the
#: subject-level medians cannot say *which* regions the search mirrors and which it
#: freezes, and on an atlas with named regions that is the anatomically legible half
#: of the result. Every quantity is the per-subject mean over the same S'-best
#: restarts the subject rows use, so the two files cannot disagree.
NODE_FIELDS = ["method", "density", "node", "label", "hemisphere", "lobe", "network",
               "cortical", "n_subjects", "homologue_rate", "fixed_rate",
               "cross_hemisphere_rate", "prox", "same_network_excess"]


def density_key(token):
    """Match ``hemispheric_alignment.density_key`` so the two CSVs join."""
    return f"{int(token):03d}" if token.isdigit() else token


def load_graphs(graphs_dir):
    """``{density: {subject index: adjacency}}``, keyed as the pickles store them."""
    graphs = {}
    for name in sorted(os.listdir(graphs_dir)):
        match = re.match(r".*nNodes(\d+)_density(\d+|OMSTk?\d*)\.p$", name)
        if not match:
            continue
        with open(os.path.join(graphs_dir, name), "rb") as handle:
            graphs[density_key(match.group(2))] = pickle.load(handle)
    return graphs


def consensus_distance(per_subject):
    """Hop distance on the edges most subjects agree on -- the sensitivity frame."""
    import scipy.sparse.csgraph as csg

    mean = np.mean([A for _, A in sorted(per_subject.items())], axis=0)
    reference = (mean >= CONSENSUS).astype(float)
    D = csg.shortest_path(reference, unweighted=True, directed=False)
    if not np.isfinite(D).all():
        raise ValueError(f"consensus graph at threshold {CONSENSUS} is disconnected; "
                         f"the hop frame is undefined -- lower the threshold")
    return D


def proximity(perm, lr, D):
    """Per-node closeness to pi_LR, anchored on the identity. Returns the node vector.

    The normaliser is the node's *own* distance to its homologue, so the scale reads:

        sigma(i) = pi_LR(i)   ->  1     the homologue itself
        sigma(i) = i          ->  0     the node stayed put
        negative              ->        landed farther from the homologue than
                                        freezing the node would have

    Not a chance normaliser (mean distance of any region to the homologue): under that
    the identity scores 0.266 against 0.000 for a random permutation, since a region
    sits close to its own mirror relative to an average region, so every fixed point
    reads as a two-thirds-of-the-way near miss -- QSA on SC at d=0.40 (F=86 of 90)
    scored 0.263, the identity's value, against 0.44-0.62 for genuinely mirroring
    methods.
    """
    index = np.arange(len(perm))
    targets = lr[index]
    own = D[index, targets]
    if not np.all(own > 0):
        raise ValueError("a region is at zero distance from its own homologue; "
                         "the identity anchor is undefined")
    return 1.0 - D[perm, targets] / own


def read_permutations(path):
    """Every restart's permutation, in file order."""
    with open(path) as handle:
        reader = csv.reader(handle)
        header = next(reader)
        columns = [i for i, name in enumerate(header) if name.startswith("Node_")]
        value = header.index("Value")
        return [(float(row[value]), np.array([int(float(row[i])) for i in columns]))
                for row in reader if row]


def iter_permutation_files(solutions_dir, graph_type):
    """``(method, density, subject index, path)`` over a solutions tree."""
    if not os.path.isdir(solutions_dir):
        raise FileNotFoundError(solutions_dir)
    for method in sorted(os.listdir(solutions_dir)):
        directory = os.path.join(solutions_dir, method, graph_type, "Permutations")
        if not os.path.isdir(directory):
            continue
        for name in sorted(os.listdir(directory)):
            match = PERM_RE.search(name)
            if match:
                yield (method, density_key(match.group(2)), int(match.group(3)),
                       os.path.join(directory, name))


def sprime(A, perm):
    """S' = D / (n(n-1) - F(F-1)), recomputed from the stored permutation."""
    n = A.shape[0]
    P = A[np.ix_(perm, perm)]
    defect = float(np.sum((A - P) ** 2))
    fixed = int(np.sum(perm == np.arange(n)))
    return defect / (n * (n - 1) - fixed * (fixed - 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solutions-dir", default="solutions_real_v2_fp0")
    parser.add_argument("--graphs-dir", default="data/real/graphs/SC")
    parser.add_argument("--graph-type", default="SC")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--prefix", default="real_sc_v2_fp0_proximity")
    parser.add_argument("--distance", choices=["spatial", "hops"], default="spatial",
                        help="reference frame for the graded index: MNI centroid "
                             "distance (default, independent of the data) or hops on "
                             "the group-consensus graph (sensitivity)")
    args = parser.parse_args()

    graphs = load_graphs(os.path.join(PROJECT_ROOT, args.graphs_dir))
    if not graphs:
        raise SystemExit(f"no graphs under {args.graphs_dir}")
    n = next(iter(next(iter(graphs.values())).values())).shape[0]
    if n != 90:
        raise SystemExit(f"the atlas frames are AAL90; these graphs are n={n}")
    lr = np.array(homotopic_permutation(n))

    distances = ({density: mni_distance() for density in graphs}
                 if args.distance == "spatial"
                 else {density: consensus_distance(per_subject)
                       for density, per_subject in graphs.items()})

    lr_reference = {(density, index): sprime(A, lr)
                    for density, per_subject in graphs.items()
                    for index, A in per_subject.items()}

    network = same_network()
    cortical = is_cortical()

    # Best restart per (method, density, subject), by the scorer's rule: strict <
    # over restarts in file order, so the first of a tied set wins.
    best = {}
    for method, density, index, path in iter_permutation_files(
            os.path.join(PROJECT_ROOT, args.solutions_dir), args.graph_type):
        if density not in graphs or index not in graphs[density]:
            continue
        A = graphs[density][index]
        for _, perm in read_permutations(path):
            score = sprime(A, perm)
            key = (method, density, index)
            if key not in best or score < best[key][0]:
                best[key] = (score, perm)

    rows = []
    node_rows = defaultdict(list)     # (method, density) -> per-subject node vectors
    for (method, density, index), (score, perm) in sorted(best.items()):
        reference = lr_reference[(density, index)]
        prox = proximity(perm, lr, distances[density])
        off = perm != lr                      # the regions the binary rate discards
        hit = network[perm, lr[np.arange(n)]]
        # What the identity would have scored on this node. Subtracting it puts the
        # do-nothing solution at 0 without dropping the frozen nodes from the mean.
        idle = network[np.arange(n), lr[np.arange(n)]]
        excess = hit.astype(float) - idle.astype(float)
        rows.append({
            "method": method, "density": density, "subject": index,
            "S_prime": score, "S_prime_LR": reference,
            "outcome": ("win" if score < reference - TOL
                        else "lose" if score > reference + TOL else "tie"),
            "homologue_rate": float((perm == lr).mean()),
            "cross_hemisphere_rate": float((perm % 2 != np.arange(n) % 2).mean()),
            "prox": float(prox.mean()),
            "prox_nonhomologous": float(prox[off].mean()) if off.any() else float("nan"),
            "same_network_rate": float(hit.mean()),
            "same_network_rate_nonhomologous": (float(hit[off].mean()) if off.any()
                                                else float("nan")),
            "same_network_rate_cortical": float(hit[cortical].mean()),
            "same_network_excess": float(excess.mean()),
            "same_network_excess_nonhomologous": (float(excess[off].mean())
                                                  if off.any() else float("nan")),
        })
        node_rows[(method, density)].append({
            "homologue_rate": (perm == lr).astype(float),
            "fixed_rate": (perm == np.arange(n)).astype(float),
            "cross_hemisphere_rate": (perm % 2 != np.arange(n) % 2).astype(float),
            "prox": prox,
            "same_network_excess": excess,
        })

    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{args.prefix}_{args.distance}.csv")
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {os.path.relpath(path, PROJECT_ROOT)} ({len(rows)} rows, "
          f"{args.distance} frame)")

    labels = [r["label"] for r in load_atlas()]
    networks = yeo_networks()
    region_lobes = lobes()
    node_path = os.path.join(out_dir, f"{args.prefix}_{args.distance}_nodes.csv")
    with open(node_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=NODE_FIELDS)
        writer.writeheader()
        for (method, density), subjects in sorted(node_rows.items()):
            means = {field: np.mean([s[field] for s in subjects], axis=0)
                     for field in subjects[0]}
            for node in range(n):
                record = {"method": method, "density": density, "node": node,
                          "label": labels[node], "hemisphere": node % 2,
                          "lobe": region_lobes[node],
                          "network": networks[node], "cortical": bool(cortical[node]),
                          "n_subjects": len(subjects)}
                record.update({field: float(values[node])
                               for field, values in means.items()})
                writer.writerow(record)
    print(f"wrote {os.path.relpath(node_path, PROJECT_ROOT)} "
          f"({len(node_rows) * n} rows)")

    # The graded index is chance-corrected by construction (0 = an average region),
    # but the network rate is not: with unequal category sizes, a random image hits
    # the homologue's network at sum_c p_c^2, which is well above 1/8.
    sizes = np.array([network[i].sum() for i in range(n)], dtype=float)
    chance_network = float((sizes / n).mean())
    print(f"\nchance same-network rate under a uniform random image: "
          f"{chance_network:.3f}")

    by_cell = defaultdict(list)
    for row in rows:
        by_cell[(row["method"], row["density"])].append(row)
    print(f"\n{'method':<14}{'density':<10}{'n':>4}  "
          f"{'win/tie/lose':>14}  {'hom':>6}{'prox':>7}{'proxNH':>8}{'netNH':>7}")
    for (method, density), cell in sorted(by_cell.items()):
        counts = [sum(r["outcome"] == o for r in cell) for o in ("win", "tie", "lose")]
        def med(name):
            values = [r[name] for r in cell if r[name] == r[name]]
            return np.median(values) if values else float("nan")
        print(f"{method:<14}{density:<10}{len(cell):>4}  "
              f"{'/'.join(str(c) for c in counts):>14}  "
              f"{med('homologue_rate'):>6.2f}{med('prox'):>7.2f}"
              f"{med('prox_nonhomologous'):>8.2f}"
              f"{med('same_network_rate_nonhomologous'):>7.2f}")


if __name__ == "__main__":
    main()
