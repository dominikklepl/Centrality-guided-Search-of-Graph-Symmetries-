#!/usr/bin/env python3
"""Turn the HCP resting-state parcel timeseries into FC graph pickles.

Why this exists
---------------
The V2 revision answers reviewers R2.4 / R3 / R4.1 with one real dataset: 88
AAL90 *structural* connectomes (``scripts/prepare_real_graphs.py``). This adds a
second modality on a far larger cohort -- 1046 HCP resting-state subjects,
AAL116 parcel timeseries, 1200 TRs, one run each -- so that "the search finds an
approximate symmetry of a brain network" is not a statement about one modality
and 88 people.

Two questions it feeds:

1. does the symmetry search recover hemispheric symmetry in functional
   connectivity, as it does in SC at mid density;
2. does the symmetry structure carry subject-level information (sex),
   ``scripts/fc_sex_prediction.py``.

Preprocessing decisions, each forced by something concrete:

* **First 90 columns only.** AAL116 = AAL90 cortical/subcortical + 26
  cerebellum/vermis parcels. The cerebellar parcels have poor coverage in the
  HCP field of view, and the hemispheric permutation pi_LR is defined on the
  interleaved AAL90 ordering. Columns 90+ are dropped.
* **The L/R interleave is asserted, not assumed.** Every pi_LR metric is wrong
  if the column order changes, so each even/odd column pair is checked to differ
  only by the ``_L``/``_R`` suffix. An assertion, not a comment.
* **Plain Pearson on the raw parcel series.** The timeseries are already
  denoised; nothing further is regressed out here.
* **Threshold on |r|.** The weight is the *absolute* correlation, for both the
  proportional and the OMST ladder. An edge therefore means "strong coupling of
  either sign", which is a statement the analysis has to make explicitly: the
  negative share of retained edges rises with density (~18% at 5% to ~51% at
  40%), reported per density by ``--check``. ``--signed`` writes a parallel
  sensitivity set thresholded on r itself, where 40% is the ceiling (the weakest
  retained edge is r ~ 0.04).
* **Binarise, MST-seeded.** SA/SGSA/GA/SGGA cannot consume weighted input at
  all, and every graph must be connected -- isolated nodes are interchangeable
  at zero structural cost, i.e. free symmetry. Both are exactly the SC rules, so
  ``binarise``, ``omst``, ``check_graph`` and ``graph_diagnostics`` are imported
  from ``prepare_real_graphs`` rather than reimplemented. At 5% the MST forces
  in only ~14 of ~200 edges (the top-200 |r| edges nearly contain a spanning
  tree already), so the set is not an artefact of the seeding.

The adopted set is the four proportional densities **5 / 10 / 15 / 40%**, the
same ladder as SC, so the two modalities are read on one axis. The OMST ladder is
opt-in (``--omst-k``) and not part of the adopted FC set.

Output is the layout ``src/utils/experiment_utils.py`` parses, so no runner needs
a new code path:

    data/real/graphs/FC/FC_nNodes90_density{5,10,15,40}.p
    data/real/graphs/FC/subject_index.csv        # graph_index,subject_file
    data/real/graphs/FC/subject_covariates.csv   # sex/age/motion/tSNR per graph

    SYM_TEST_DIR=data/real/graphs SOLUTIONS_DIR=solutions_real_fc \\
    python run_tabu.py --all --graph-type FC

Inclusion: **all 1046 subjects**. ``qc_pass`` in ``info.csv`` is exactly
``tsnr_median >= 30`` and is badly sex-confounded (70.6% of F pass against 44.3%
of M), so filtering on it would build a two-thirds-female sample and discard
sex-linked variance. tSNR and ``fd_mean`` are carried as covariates instead, and
the classification adds a tSNR-matched sensitivity subsample.

Usage:
    python scripts/prepare_hcp_graphs.py --check
    python scripts/prepare_hcp_graphs.py --signed --out-dir data/real/graphs/FC_signed
"""

import argparse
import csv
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

from prepare_real_graphs import (binarise, check_graph, graph_diagnostics,  # noqa: E402
                                omst)

DEFAULT_SOURCE = "data/real/hcp"
DEFAULT_OUTPUT = "data/real/graphs/FC"
GRAPH_TYPE = "FC"
DEFAULT_DENSITIES = (5, 10, 15, 40)

#: AAL116 columns 0..89 are the AAL90 set, interleaved L/R; 90.. are cerebellum
#: and vermis, dropped (poor HCP coverage, and pi_LR is defined on AAL90).
N_ROI = 90

#: The covariates the classification needs, straight out of info.csv.
COVARIATES = ("sex", "age", "fd_mean", "tsnr_median", "qc_pass")


def load_info(source):
    """``info.csv`` as a dict of subject id (string) to row dict."""
    path = os.path.join(source, "info.csv")
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row["sub_id"]: row for row in rows}


def assert_interleaved(columns):
    """Every even/odd column pair must be one region's ``_L``/``_R`` homologues.

    pi_LR = [1, 0, 3, 2, ...] and ``hemisphere(i) = i % 2`` are both hard-coded
    downstream (``src/data/aal90_labels.py``,
    ``scripts/hemispheric_alignment.py``). A reordered atlas would silently turn
    every homologue_rate into noise, so this is checked on the data.
    """
    for i in range(0, len(columns), 2):
        left, right = columns[i], columns[i + 1]
        assert left.endswith("_L") and right.endswith("_R"), (
            f"columns {i},{i+1} are not an L,R pair: {left!r}, {right!r}")
        assert left[:-2] == right[:-2], (
            f"columns {i},{i+1} are not the same region: {left!r}, {right!r}")


def load_subject(path, signed=False):
    """One subject's FC matrix: Pearson r over the first 90 AAL parcels.

    Returns ``(W, C)`` -- the thresholding weight and the raw signed
    correlation. ``W`` is ``|r|`` unless ``signed``, and both have a zero
    diagonal.
    """
    import pandas as pd

    frame = pd.read_parquet(path)
    frame = frame.iloc[:, :N_ROI]
    assert_interleaved(list(frame.columns))

    timeseries = frame.to_numpy(dtype=float)
    assert np.isfinite(timeseries).all(), f"{path}: non-finite timeseries"
    assert (timeseries.std(axis=0) > 0).all(), f"{path}: zero-variance parcel"

    C = np.corrcoef(timeseries.T)
    np.fill_diagonal(C, 0.0)
    W = C.copy() if signed else np.abs(C)
    return W, C


def negative_share(A, C):
    """Fraction of the retained edges whose underlying correlation is negative.

    Under |r| thresholding an edge means "strong coupling of either sign", and
    the mix shifts with density. Reported as a standing diagnostic rather than
    left implicit.
    """
    iu = np.triu_indices(A.shape[0], k=1)
    kept = A[iu] > 0
    if not kept.any():
        return float("nan")
    return float((C[iu][kept] < 0).mean())


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=DEFAULT_SOURCE,
                        help="directory of per-subject parquet timeseries")
    parser.add_argument("--out-dir", default=DEFAULT_OUTPUT,
                        help="directory the graph pickles are written to")
    parser.add_argument("--densities", type=int, nargs="+",
                        default=list(DEFAULT_DENSITIES),
                        help="edge densities in percent")
    parser.add_argument("--omst-k", type=int, nargs="+", default=[],
                        help="also write OMST sets at these fixed tree counts. "
                             "Not part of the adopted FC set; the proportional "
                             "ladder is what matches SC")
    parser.add_argument("--signed", action="store_true",
                        help="threshold on r rather than |r| -- the sensitivity "
                             "arm. Pair it with a separate --out-dir; the "
                             "filenames are otherwise identical")
    parser.add_argument("--limit", type=int, default=None,
                        help="first N subjects only, for a smoke run")
    parser.add_argument("--check", action="store_true",
                        help="assert the output invariants (symmetric, binary, "
                             "zero diagonal, exact edge count, one component)")
    args = parser.parse_args()

    source = os.path.join(PROJECT_ROOT, args.source)
    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    info = load_info(source)
    subjects = sorted(d for d in os.listdir(source)
                      if os.path.isdir(os.path.join(source, d)))
    missing = [s for s in subjects if s not in info]
    if missing:
        raise SystemExit(f"{len(missing)} subject directories absent from "
                         f"info.csv, e.g. {missing[:3]}")
    if args.limit is not None:
        subjects = subjects[:args.limit]
    print(f"{len(subjects)} subjects in {args.source}, "
          f"thresholding on {'r' if args.signed else '|r|'}")

    # One pass over the parquet files; thresholding four densities is cheap
    # beside parsing 1046 x 1200 x 116 timeseries.
    weighted, signed_fc, rows = {}, {}, []
    for index, sub_id in enumerate(subjects):
        path = os.path.join(source, sub_id, "aal116_01.parquet")
        W, C = load_subject(path, signed=args.signed)
        weighted[index] = W
        signed_fc[index] = C
        iu = np.triu_indices(N_ROI, k=1)
        row = {"graph_index": index, "sub_id": sub_id,
               "mean_abs_r": float(np.abs(C[iu]).mean())}
        row.update({key: info[sub_id][key] for key in COVARIATES})
        rows.append(row)
        if (index + 1) % 200 == 0:
            print(f"  read {index + 1}/{len(subjects)}")

    with open(os.path.join(out_dir, "subject_index.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["graph_index", "subject_file"])
        for row in rows:
            writer.writerow([row["graph_index"], row["sub_id"]])

    covariate_path = os.path.join(out_dir, "subject_covariates.csv")
    with open(covariate_path, "w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["graph_index", "sub_id", *COVARIATES, "mean_abs_r"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote subject_index.csv and "
          f"{os.path.relpath(covariate_path, PROJECT_ROOT)}")

    for density in args.densities:
        graphs = {}
        isolated_total = fragmented = forced_total = 0
        negatives = []
        for index, W in weighted.items():
            A, n_edges = binarise(W, density / 100.0, connect=True)
            if args.check:
                check_graph(A, n_edges)
            isolated, components = graph_diagnostics(A)
            if args.check:
                assert components == 1, (
                    f"subject {index} at {density}% has {components} components "
                    "despite the spanning-tree seed")
            isolated_total += isolated
            fragmented += components > 1
            plain, _ = binarise(W, density / 100.0, connect=False)
            forced_total += int((A > plain).sum()) // 2
            negatives.append(negative_share(A, signed_fc[index]))
            graphs[index] = A

        out_path = os.path.join(
            out_dir, f"{GRAPH_TYPE}_nNodes{N_ROI}_density{density}.p")
        with open(out_path, "wb") as handle:
            pickle.dump(graphs, handle)

        edges = int(next(iter(graphs.values())).sum()) // 2
        print(f"density {density:>2}%: {edges} edges per subject, "
              f"{isolated_total} isolated nodes, "
              f"{fragmented}/{len(graphs)} subjects disconnected, "
              f"{forced_total} edges forced in by the tree seed "
              f"({forced_total / len(graphs):.1f} per subject), "
              f"negative share of kept edges "
              f"mean={np.mean(negatives):.3f} max={np.max(negatives):.3f} "
              f"-> {os.path.relpath(out_path, PROJECT_ROOT)}")

    for k in args.omst_k:
        if k < 2:
            raise SystemExit("--omst-k 1 is a single spanning tree; the ladder "
                             "starts at k=2 (see prepare_real_graphs.py)")
        graphs = {}
        fragmented = 0
        negatives = []
        for index, W in weighted.items():
            A, n_edges, _ = omst(W, fixed_k=k)
            if args.check:
                check_graph(A, n_edges)
            _, components = graph_diagnostics(A)
            fragmented += components > 1
            negatives.append(negative_share(A, signed_fc[index]))
            graphs[index] = A

        out_path = os.path.join(
            out_dir, f"{GRAPH_TYPE}_nNodes{N_ROI}_densityOMSTk{k}.p")
        with open(out_path, "wb") as handle:
            pickle.dump(graphs, handle)

        edges = int(next(iter(graphs.values())).sum()) // 2
        print(f"OMST k={k:<3}: {edges} edges per subject "
              f"({200.0 * edges / (N_ROI * (N_ROI - 1)):.1f}% density), "
              f"{fragmented}/{len(graphs)} subjects disconnected, "
              f"negative share mean={np.mean(negatives):.3f} "
              f"-> {os.path.relpath(out_path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
