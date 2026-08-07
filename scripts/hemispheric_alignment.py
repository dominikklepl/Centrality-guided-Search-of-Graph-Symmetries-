#!/usr/bin/env python3
"""Score the real-connectome solutions and measure how hemispheric they are.

Why
---
Task card ``compute-02`` (reviewers R2.4, R3, R4.1). On a real connectome there
is no known full automorphism, so S' alone cannot say whether a solution is
"right". What a connectome *does* have is one piece of partial ground truth: the
left-right homotopic mapping pi_LR, which sends every AAL region to its
contralateral homologue. This script therefore reports two things per solution:
how good it is (S') and how much of it is hemispheric (agreement with pi_LR).

Nothing here asserts that a low-S' solution disagreeing with pi_LR is wrong. The
homotopic map is a reference point, not a target.

Why the values are recomputed
-----------------------------
The run scripts score a restart with S = ||A - PAP^T||_F^2 / (n(n-1)) and pick
their best restart by ``np.argmin`` over that, while the paper reports S', which
divides by ``n(n-1) - F(F-1)``. The two disagree exactly when restarts differ in
their fixed-point counts. ``scripts/collect_results.py`` documents the same
problem for the synthetic runs and solves it the same way: read the per-restart
permutations back and recompute. Only the stored permutation is trusted here.

Baselines
---------
No analytic null is asserted for the alignment metrics. The ``random`` method is
one of the seven, run on the same graphs, so it supplies the empirical null;
pi_LR is emitted as its own pseudo-method (``hemispheric_LR``) so it appears in
every table and every paired test.

Usage
-----
    python scripts/hemispheric_alignment.py
    python scripts/hemispheric_alignment.py --solutions-dir solutions_real \\
        --graphs-dir data/real/graphs/SC --out-dir results

    # the HCP functional connectomes, same metrics, different modality
    python scripts/hemispheric_alignment.py --graph-type FC \\
        --graphs-dir data/real/graphs/FC --solutions-dir solutions_real_fc \\
        --prefix hcp_fc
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
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import hyperopt_common as hc  # noqa: E402
from src.data.aal90_labels import AAL90_LABELS, hemisphere, homotopic_permutation  # noqa: E402

#: Default graph type, i.e. the sub-directory of the solutions tree. SC is the
#: structural set; FC is the HCP functional set, which carries the identical
#: parcellation and so the identical pi_LR and every metric here unchanged.
DEFAULT_GRAPH_TYPE = "SC"


def density_key(token):
    """Normalise a filename density token into a sortable key.

    Densities are percentages except for the OMST-filtered set, whose edge count
    is chosen per subject and so has no single percentage. Numbers are zero-padded
    to a fixed width so string ordering matches numeric ordering, and OMST sorts
    last as the odd one out.
    """
    return f"{int(token):03d}" if token.isdigit() else token
LR_METHOD = "hemispheric_LR"

#: Permutation CSVs are {method}_permutations_{stem}_sim{index}.csv, where the
#: stem carries the size and density.
PERM_RE = re.compile(r"_permutations_.*nNodes(\d+)_density(\d+|OMSTk?\d*)_sim(\d+)\.csv$")

RUN_FIELDS = [
    "method", "density", "subject_index", "subject_file", "restart", "n",
    "S", "S_prime", "fixed_points",
    "homologue_rate", "cross_hemisphere_rate", "involution_rate",
    "cayley_distance", "cayley_distance_norm",
    "S_prime_LR", "S_prime_gap", "S_prime_ratio",
]


# --------------------------------------------------------------------------
# Alignment metrics
# --------------------------------------------------------------------------


def alignment_metrics(perm, lr):
    """How close a permutation sits to the homotopic mapping.

    Args:
        perm: the solution, as a permutation vector.
        lr: pi_LR for the same parcellation.

    Returns:
        homologue_rate: fraction of regions sent to their contralateral
            homologue -- exact agreement with pi_LR. Chance level is 1/(n-1).
        cross_hemisphere_rate: fraction sent to *some* region of the other
            hemisphere. Weaker than the above and worth separating from it: a
            solution can be thoroughly midline-crossing without being homotopic.
            Chance level is (n/2)/(n-1).
        involution_rate: fraction of regions with pi(pi(i)) = i. pi_LR is an
            involution, so this says whether the solution even lives in the
            order-2 class that homotopic symmetry belongs to.
        cayley_distance: minimum number of transpositions taking the solution to
            pi_LR, i.e. n minus the number of cycles of pi o pi_LR^-1. This is
            the metric answer to "how far apart are the two permutations".
            Exact agreement is not: two permutations can be one swap apart and
            still agree on no region at all, which would read as maximally
            different under homologue_rate. Normalised by n-1, the maximum for
            an n-element permutation, so 0 = identical and 1 = as far as
            possible.
    """
    perm = np.asarray(perm, dtype=int)
    lr = np.asarray(lr, dtype=int)
    n = len(perm)

    homologue = float(np.mean(perm == lr))
    crossing = float(np.mean((perm % 2) != (np.arange(n) % 2)))
    involution = float(np.mean(perm[perm] == np.arange(n)))

    # pi o pi_LR^-1; pi_LR is an involution, so its inverse is itself, but the
    # inverse is built explicitly rather than relying on that.
    lr_inverse = np.empty(n, dtype=int)
    lr_inverse[lr] = np.arange(n)
    composed = perm[lr_inverse]
    cayley = n - count_cycles(composed)

    return homologue, crossing, involution, cayley, cayley / (n - 1)


def count_cycles(perm):
    """Number of cycles in a permutation, fixed points included."""
    perm = np.asarray(perm, dtype=int)
    seen = np.zeros(len(perm), dtype=bool)
    cycles = 0
    for start in range(len(perm)):
        if seen[start]:
            continue
        cycles += 1
        node = start
        while not seen[node]:
            seen[node] = True
            node = perm[node]
    return cycles


def score(A, perm, lr):
    """Every per-solution quantity for one permutation on one graph."""
    n = A.shape[0]
    metrics = hc.symmetry_metrics(A, hc.perm_to_matrix(perm, n))
    homologue, crossing, involution, cayley, cayley_norm = alignment_metrics(perm, lr)
    return {
        "n": n,
        # Kept on the record so the per-node figure can reuse the S'-best
        # restart the summary picked, instead of re-reading and re-scoring
        # every CSV. Not written to the runs table -- see RUN_FIELDS.
        "perm": list(perm),
        "S": metrics["S"],
        "S_prime": metrics["S_prime"],
        "fixed_points": metrics["fixed_points"],
        "homologue_rate": homologue,
        "cross_hemisphere_rate": crossing,
        "involution_rate": involution,
        "cayley_distance": cayley,
        "cayley_distance_norm": cayley_norm,
    }


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def load_graphs(graphs_dir):
    """{density: {subject index: adjacency matrix}} from the prepared pickles."""
    graphs = {}
    for name in sorted(os.listdir(graphs_dir)):
        match = re.search(r"nNodes(\d+)_density(\d+|OMSTk?\d*)\.p$", name)
        if not match:
            continue
        with open(os.path.join(graphs_dir, name), "rb") as handle:
            graphs[density_key(match.group(2))] = pickle.load(handle)
    if not graphs:
        raise SystemExit(f"no graph pickles in {graphs_dir}; "
                         "run scripts/prepare_real_graphs.py first")
    return graphs


def load_subject_index(graphs_dir):
    """{graph index: source CSV name}, for provenance in the output tables."""
    path = os.path.join(graphs_dir, "subject_index.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as handle:
        return {int(row["graph_index"]): row["subject_file"]
                for row in csv.DictReader(handle)}


def iter_permutation_files(solutions_dir, graph_type=DEFAULT_GRAPH_TYPE):
    """(method, density, subject index, path) for every per-restart CSV."""
    if not os.path.isdir(solutions_dir):
        raise SystemExit(f"no solutions tree at {solutions_dir}")
    for method in sorted(os.listdir(solutions_dir)):
        perm_dir = os.path.join(solutions_dir, method, graph_type, "Permutations")
        if not os.path.isdir(perm_dir):
            continue
        for name in sorted(os.listdir(perm_dir)):
            match = PERM_RE.search(name)
            if not match:
                continue
            yield (method, density_key(match.group(2)), int(match.group(3)),
                   os.path.join(perm_dir, name))


def read_permutations(path):
    """The per-restart permutation vectors stored in one solution CSV.

    Columns are ``Run, Value, Fixed_Points, Node_0, ..., Node_{n-1}``. Only the
    node columns are read: ``Value`` is S, computed by the runner, and this
    script recomputes both metrics from the permutation itself.
    """
    perms = []
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            return perms
        node_columns = [i for i, name in enumerate(header)
                        if name.startswith("Node_")]
        if not node_columns:
            raise ValueError(f"{path}: no Node_* columns; unexpected layout")
        for row in reader:
            if not row:
                continue
            perms.append([int(float(row[i])) for i in node_columns])
    return perms


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


def median_iqr(values):
    """Median and interquartile range of a list, as a 3-tuple."""
    array = np.asarray(values, dtype=float)
    return (float(np.median(array)),
            float(np.percentile(array, 25)),
            float(np.percentile(array, 75)))


def wilcoxon(differences):
    """Wilcoxon signed-rank p-value, or NaN when scipy is unavailable.

    Paired across subjects: the same 88 connectomes are solved by every method,
    so a paired test is the right one and no normality assumption is needed.
    Zero differences are dropped, which is what ``wilcoxon`` does by default.
    """
    array = np.asarray([d for d in differences if d == d], dtype=float)
    if array.size == 0 or np.all(array == 0):
        return float("nan")
    try:
        from scipy.stats import wilcoxon as scipy_wilcoxon
    except ImportError:
        return float("nan")
    try:
        return float(scipy_wilcoxon(array).pvalue)
    except ValueError:  # all-zero differences after filtering
        return float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solutions-dir", default="solutions_real")
    parser.add_argument("--graphs-dir", default="data/real/graphs/SC")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--prefix", default="real_sc")
    parser.add_argument("--graph-type", default=DEFAULT_GRAPH_TYPE,
                        help="the graph-type sub-directory inside the solutions "
                             "tree, and the one the pickles were written under: "
                             "SC (structural) or FC (HCP functional)")
    args = parser.parse_args()

    graphs_dir = os.path.join(PROJECT_ROOT, args.graphs_dir)
    solutions_dir = os.path.join(PROJECT_ROOT, args.solutions_dir)
    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    graphs = load_graphs(graphs_dir)
    subjects = load_subject_index(graphs_dir)
    n = next(iter(next(iter(graphs.values())).values())).shape[0]
    lr = homotopic_permutation(n)

    # S'(pi_LR) per graph: the reference every solution is compared against, and
    # a row in its own right.
    lr_reference = {
        (density, index): hc.symmetry_metrics(A, hc.perm_to_matrix(lr, n))["S_prime"]
        for density, per_subject in graphs.items()
        for index, A in per_subject.items()
    }

    rows = []

    for density, per_subject in sorted(graphs.items()):
        for index, A in sorted(per_subject.items()):
            record = score(A, lr, lr)
            record.update({
                "method": LR_METHOD, "density": density, "subject_index": index,
                "subject_file": subjects.get(index, ""), "restart": 0,
                "S_prime_LR": lr_reference[(density, index)],
                "S_prime_gap": 0.0, "S_prime_ratio": 1.0,
            })
            rows.append(record)

    missing = set()
    for method, density, index, path in iter_permutation_files(solutions_dir,
                                                               args.graph_type):
        if density not in graphs or index not in graphs[density]:
            missing.add((density, index))
            continue
        A = graphs[density][index]
        reference = lr_reference[(density, index)]
        for restart, perm in enumerate(read_permutations(path)):
            if len(perm) != n:
                raise ValueError(f"{path}: permutation of length {len(perm)}, "
                                 f"expected {n}")
            record = score(A, perm, lr)
            record.update({
                "method": method, "density": density, "subject_index": index,
                "subject_file": subjects.get(index, ""), "restart": restart,
                "S_prime_LR": reference,
                "S_prime_gap": record["S_prime"] - reference,
                "S_prime_ratio": (record["S_prime"] / reference
                                  if reference > 0 else float("nan")),
            })
            rows.append(record)

    if missing:
        print(f"warning: {len(missing)} solution files have no matching graph "
              f"(density, index): {sorted(missing)[:5]}...")

    runs_path = os.path.join(out_dir, f"{args.prefix}_runs.csv")
    with open(runs_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in RUN_FIELDS})
    print(f"wrote {os.path.relpath(runs_path, PROJECT_ROOT)} ({len(rows)} rows)")

    # ---- best restart per (method, density, subject), chosen by S' ----------
    best = {}
    for row in rows:
        key = (row["method"], row["density"], row["subject_index"])
        if key not in best or row["S_prime"] < best[key]["S_prime"]:
            best[key] = row

    metric_names = ["S", "S_prime", "fixed_points", "homologue_rate",
                    "cross_hemisphere_rate", "involution_rate",
                    "cayley_distance", "cayley_distance_norm", "S_prime_gap"]

    by_cell = defaultdict(list)
    for (method, density, _), row in best.items():
        by_cell[(method, density)].append(row)

    # Paired tests need the same subject on both sides, so index by subject.
    indexed = defaultdict(dict)
    for (method, density, index), row in best.items():
        indexed[(method, density)][index] = row

    summary_path = os.path.join(out_dir, f"{args.prefix}_summary.csv")
    with open(summary_path, "w", newline="") as handle:
        fields = (["method", "density", "n_subjects"]
                  + [f"{m}_{stat}" for m in metric_names
                     for stat in ("median", "q25", "q75")]
                  + ["p_vs_random_S_prime", "p_vs_LR_S_prime",
                     "p_vs_random_homologue_rate"])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for (method, density), cell in sorted(by_cell.items()):
            record = {"method": method, "density": density,
                      "n_subjects": len(cell)}
            for name in metric_names:
                median, q25, q75 = median_iqr([row[name] for row in cell])
                record[f"{name}_median"] = median
                record[f"{name}_q25"] = q25
                record[f"{name}_q75"] = q75

            for label, other, metric in (
                ("p_vs_random_S_prime", "random", "S_prime"),
                ("p_vs_LR_S_prime", LR_METHOD, "S_prime"),
                ("p_vs_random_homologue_rate", "random", "homologue_rate"),
            ):
                reference = indexed.get((other, density), {})
                mine = indexed[(method, density)]
                shared = sorted(set(mine) & set(reference))
                record[label] = (float("nan") if method == other or not shared
                                 else wilcoxon([mine[i][metric] - reference[i][metric]
                                                for i in shared]))
            writer.writerow(record)
    print(f"wrote {os.path.relpath(summary_path, PROJECT_ROOT)}")

    # ---- per-node homologue agreement, for the figure ----------------------
    # Uses the S'-best restart per subject -- the same solution the summary
    # describes, so the figure and the table cannot disagree.
    node_path = os.path.join(out_dir, f"{args.prefix}_node_agreement.csv")
    best_perms = defaultdict(list)
    for (method, density, _), row in best.items():
        best_perms[(method, density)].append(np.asarray(row["perm"], dtype=int))

    lr_array = np.asarray(lr, dtype=int)
    with open(node_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "density", "node", "label", "hemisphere",
                         "homologue_rate", "n_subjects"])
        for (method, density), perms in sorted(best_perms.items()):
            stacked = np.vstack(perms)
            rate = (stacked == lr_array).mean(axis=0)
            for node in range(n):
                label = AAL90_LABELS[node] if n == len(AAL90_LABELS) else f"node_{node}"
                writer.writerow([method, density, node, label, hemisphere(node),
                                 float(rate[node]), len(perms)])
    print(f"wrote {os.path.relpath(node_path, PROJECT_ROOT)}")

    # ---- per-node agreement, per subject -----------------------------------
    # The file above is averaged over subjects, which is what the figure wants
    # and is useless as a feature: block N of scripts/fc_sex_prediction.py needs
    # one row per (subject, node). `agree_fraction` is the fraction of that
    # subject's *restarts* in which node i mapped to its homologue, so it carries
    # the within-subject consistency of the homotopic match rather than a single
    # restart's coin flip. Both files are emitted; the averaged one is unchanged.
    subject_path = os.path.join(out_dir,
                                f"{args.prefix}_node_agreement_subject.csv")
    per_subject_perms = defaultdict(list)
    for row in rows:
        per_subject_perms[(row["method"], row["density"], row["subject_index"])] \
            .append(np.asarray(row["perm"], dtype=int))

    with open(subject_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "density", "subject_index", "node",
                         "agree_fraction", "n_restarts"])
        for (method, density, index), perms in sorted(per_subject_perms.items()):
            stacked = np.vstack(perms)
            rate = (stacked == lr_array).mean(axis=0)
            for node in range(n):
                writer.writerow([method, density, index, node,
                                 float(rate[node]), len(perms)])
    print(f"wrote {os.path.relpath(subject_path, PROJECT_ROOT)} "
          f"({len(per_subject_perms) * n} rows)")


if __name__ == "__main__":
    main()
