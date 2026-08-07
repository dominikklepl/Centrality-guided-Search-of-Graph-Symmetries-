#!/usr/bin/env python3
"""Does the approximate-symmetry structure of a functional connectome predict sex?

The confirmatory analysis pre-registered in ``docs/prereg_fc_sex.md``. Nothing
here is decided at runtime: the blocks, the primary hypothesis
(``AUC(C1+T+N) > AUC(C1+T)``), the estimator, the fold scheme, the multiplicity
family and the falsification criteria are all in that file, whose commit hash is
written into ``results/fc_sex_symmetry_run_metadata.json``. A run whose metadata
points at a prereg commit *later* than the first scored run is not confirmatory.

Features come from ``scripts/fc_features.py`` and are never computed here.

Stages (``--stages``, default all that the inputs support):

    blocks      nested CV per feature block -> _block_auc.csv, _cv_scores.csv.gz
    increment   paired bootstrap dAUC + increment permutation -> _increment.csv
    permutation label-permutation null per block -> _permutation_null.csv.gz
    region      per-node effects for block N, max-statistic FWER -> _region_effects.csv
    confound    residualisation arm + proxy-risk table -> _confound_check.csv
    matching    tSNR-matched subsamples -> _matching.csv
    leakage     similarity, pseudo-family grouped CV curve -> _leakage*.csv

Usage:
    python scripts/fc_sex_prediction.py --quick            # end-to-end, cheap
    python scripts/fc_sex_prediction.py --shuffle-labels   # must give AUC ~ 0.5
    python scripts/fc_sex_prediction.py                    # confirmatory
"""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from joblib import Parallel, delayed  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.stats import chi2, mannwhitneyu, norm, spearmanr  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin, clone  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.feature_selection import VarianceThreshold  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import (average_precision_score,  # noqa: E402
                             balanced_accuracy_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold,  # noqa: E402
                                     StratifiedKFold)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.data.aal90_labels import AAL90_LABELS  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402

PREFIX = "fc_sex_symmetry"
PREREG = "docs/prereg_fc_sex.md"
SEED = 20260807
C_GRID = np.logspace(-4, 4, 17)
CONFOUNDS = ("age", "fd_mean", "tsnr_median")

#: Every block the pre-registration defines, as a tuple of feature atoms.
#: "E" is the edge matrix; the rest name manifest blocks. The combinations are
#: fixed here rather than composed at runtime, because the primary hypothesis is
#: a statement about one of these keys.
BLOCK_SPECS = {
    "C0": ("C0",),
    "C1": ("C0", "C1"),
    "T": ("T",),
    "H": ("H",),
    "S": ("S_cost", "S_align"),
    "N": ("N",),
    "E": ("E",),
    "C1+T": ("C0", "C1", "T"),
    "C1+T+H": ("C0", "C1", "T", "H"),
    "C1+T+S": ("C0", "C1", "T", "S_cost", "S_align"),
    "C1+T+N": ("C0", "C1", "T", "N"),
    "C1+T+E": ("C0", "C1", "T", "E"),
}

def logistic(unpenalised=False, **kwargs):
    """``LogisticRegression`` spelled for whichever sklearn is installed.

    sklearn 1.8 deprecated ``penalty=`` in favour of ``l1_ratio`` (0 = ridge) and
    ``C=inf`` for no penalty at all; earlier versions reject ``l1_ratio`` with
    lbfgs. The cluster and the workstation do not have to agree on the version,
    so the spelling is chosen here rather than in five call sites.
    """
    import sklearn
    modern = tuple(int(p) for p in sklearn.__version__.split(".")[:2]) >= (1, 8)
    if modern:
        kwargs["l1_ratio"] = 0.0
        if unpenalised:
            kwargs["C"] = np.inf
    else:
        kwargs["penalty"] = None if unpenalised else "l2"
    # tol is tightened from the 1e-4 default deliberately. At 1e-4 the block-E
    # PCA rotation looks lossy (max |difference| 0.46 on a decision function of
    # sd 6.6) purely because lbfgs stops early in two different coordinate
    # systems; at 1e-6 the same comparison is 1e-4, i.e. the rotation is exact
    # and the residual is arithmetic. See --check-pca.
    return LogisticRegression(solver="lbfgs", max_iter=20000, tol=1e-6, **kwargs)


#: The confirmatory multiplicity family: (test block, reference block).
#: Everything else this script writes is exploratory and is labelled so in the
#: `family` column of its output.
CONFIRMATORY_INCREMENTS = (("C1+T+H", "C1+T"), ("C1+T+S", "C1+T"),
                           ("C1+T+N", "C1+T"), ("C1+T+E", "C1+T"),
                           ("C1+T", "C1"))
PRIMARY = ("C1+T+N", "C1+T")


# --------------------------------------------------------------------------
# Feature assembly
# --------------------------------------------------------------------------


class ConfoundResidualiser(BaseEstimator, TransformerMixin):
    """Regress the features on the first ``n_confounds`` columns and drop them.

    Fitted on the training fold only, which is the whole point: a residualiser
    fitted on all subjects leaks the test fold's confound-feature relationship.
    It is a *lower* bound on adjusted signal, not a correction -- tSNR is itself
    sex-associated, so removing its span removes real sex variance too.
    """

    def __init__(self, n_confounds=len(CONFOUNDS)):
        self.n_confounds = n_confounds

    def fit(self, X, y=None):
        Z = np.hstack([X[:, :self.n_confounds], np.ones((len(X), 1))])
        R = X[:, self.n_confounds:]
        self.coef_, *_ = np.linalg.lstsq(Z, R, rcond=None)
        return self

    def transform(self, X):
        Z = np.hstack([X[:, :self.n_confounds], np.ones((len(X), 1))])
        return X[:, self.n_confounds:] - Z @ self.coef_


class Features:
    """The feature table plus the manifest that says which block owns a column."""

    def __init__(self, results_dir):
        self.table = pd.read_csv(
            os.path.join(results_dir, f"{PREFIX}_features_subject.csv"))
        self.manifest = pd.read_csv(
            os.path.join(results_dir, f"{PREFIX}_feature_manifest.csv"))
        self.edges = np.load(
            os.path.join(results_dir, f"{PREFIX}_features_edges.npy"))
        index = pd.read_csv(
            os.path.join(results_dir, f"{PREFIX}_features_edges_index.csv"))
        assert list(index["sub_id"]) == list(self.table["sub_id"]), \
            "the edge matrix rows and the subject table disagree"

        self.y = (self.table["sex"].astype(str).str.upper().str[0] == "F").astype(int).to_numpy()
        assert set(self.table["sex"].astype(str).str.upper().str[0]) <= {"F", "M"}, \
            "sex is not coded F/M"
        self.n = len(self.table)

        self.columns = {}
        for block, group in self.manifest.groupby("block"):
            present = [c for c in group["column"] if c in self.table.columns]
            if present:
                self.columns[block] = present
        # C0 columns are named in the manifest but come from the covariate file.
        self.columns.setdefault("C0", list(CONFOUNDS))

    def available(self, key):
        return all(atom == "E" or atom in self.columns for atom in BLOCK_SPECS[key])

    def matrix(self, key):
        """(X, column names) for a block key. Confounds always come first, so
        ``ConfoundResidualiser`` can find them by position."""
        parts, names = [], []
        for atom in BLOCK_SPECS[key]:
            if atom == "E":
                parts.append(self.edges.astype(float))
                names.extend([f"edge{i:04d}" for i in range(self.edges.shape[1])])
            else:
                cols = self.columns[atom]
                parts.append(self.table[cols].to_numpy(dtype=float))
                names.extend(cols)
        return np.hstack(parts), names

    def strata(self, labels=None, n_bins=3):
        """Composite stratification label: outcome x tSNR tertile x age tertile.

        ``labels`` defaults to the real sex vector. It is an argument because the
        permutation null has to stratify on the *permuted* outcome: pairing a
        permuted label with a stratum that already encodes the true one would put
        the real sex back into the fold structure -- and it shows up immediately
        as strata of four subjects instead of ~58.
        """
        labels = self.y if labels is None else labels

        def tertile(name):
            values = self.table[name].to_numpy(dtype=float)
            edges = np.nanquantile(values, np.linspace(0, 1, n_bins + 1)[1:-1])
            return np.digitize(values, edges)
        return np.asarray([f"{s}_{t}_{a}" for s, t, a in
                           zip(labels, tertile("tsnr_median"), tertile("age"))])


# --------------------------------------------------------------------------
# The estimator and the CV machinery
# --------------------------------------------------------------------------


def make_pipeline(key, residualise=False, pca=None):
    """The one estimator every block uses, so pooled scores are comparable.

    ``pca`` is applied to block E only, where an unwhitened full-rank rotation is
    a *lossless* reparameterisation under an L2 penalty (verified by
    ``--check-pca``) that cuts 4005 columns to at most n_train - 1.
    """
    steps = [("var", VarianceThreshold(0.0)),
             ("impute", SimpleImputer(strategy="median")),
             ("scale", StandardScaler())]
    if residualise:
        steps.append(("resid", ConfoundResidualiser()))
    if pca or (pca is None and "E" in BLOCK_SPECS[key]):
        steps.append(("pca", PCA(n_components=None, whiten=False, random_state=SEED)))
    steps.append(("clf", logistic()))
    return Pipeline(steps)


def make_folds(strata, n_splits, n_repeats, seed=SEED):
    """One fold assignment per repeat, reused by **every** block.

    Identical partitions are what makes the paired bootstrap and the increment
    tests valid; recomputing them per block would add a partition difference to
    every comparison.
    """
    folds = []
    for repeat in range(n_repeats):
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                   random_state=seed + repeat)
        assignment = np.empty(len(strata), dtype=int)
        for fold, (_, test) in enumerate(splitter.split(np.zeros(len(strata)), strata)):
            assignment[test] = fold
        folds.append(assignment)
    return folds


def _fit_fold(X, y, train, test, estimator, grid, inner_splits, seed):
    """One outer fold: tune C inside the training fold, score the held-out one."""
    if grid:
        search = GridSearchCV(
            estimator, {"clf__C": C_GRID}, scoring="roc_auc",
            cv=StratifiedKFold(inner_splits, shuffle=True, random_state=seed),
            n_jobs=1, refit=True)
        search.fit(X[train], y[train])
        model, chosen = search.best_estimator_, search.best_params_["clf__C"]
    else:
        model, chosen = clone(estimator).fit(X[train], y[train]), np.nan
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X[test])
    else:
        scores = model.predict_proba(X[test])[:, 1]
    return test, np.asarray(scores, dtype=float), chosen


def cross_validate(X, y, folds, estimator, inner_splits=5, n_jobs=1, grid=True,
                   seed=SEED):
    """Nested CV over the given fold assignments.

    Returns a long frame of out-of-fold decision values, z-scored **within
    fold**: a fold's decision function has its own scale and offset, so pooling
    raw values across folds would make the pooled AUC partly a measure of that
    drift.
    """
    jobs = [(repeat, fold, np.flatnonzero(assignment != fold),
             np.flatnonzero(assignment == fold))
            for repeat, assignment in enumerate(folds)
            for fold in np.unique(assignment)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        produced = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_fit_fold)(X, y, train, test, estimator, grid, inner_splits,
                               seed + repeat)
            for repeat, fold, train, test in jobs)

    rows = []
    for (repeat, fold, _, _), (test, scores, chosen) in zip(jobs, produced):
        z = (scores - scores.mean()) / (scores.std(ddof=1) or 1.0)
        rows.append(pd.DataFrame({"repeat": repeat, "fold": fold,
                                  "subject_row": test, "score": z,
                                  "y": y[test], "C": chosen}))
    return pd.concat(rows, ignore_index=True)


def repeat_metrics(scores):
    """AUC, balanced accuracy and average precision, one row per repeat.

    Balanced accuracy thresholds the within-fold z-score at 0. It is reported
    because an AUC of 0.58 with no usable operating point should not be called
    classification -- not as a second headline.
    """
    rows = []
    for repeat, group in scores.groupby("repeat"):
        rows.append({
            "repeat": repeat,
            "auc": roc_auc_score(group["y"], group["score"]),
            "balanced_accuracy": balanced_accuracy_score(group["y"],
                                                         group["score"] > 0),
            "average_precision": average_precision_score(group["y"], group["score"]),
        })
    return pd.DataFrame(rows)


def pooled(scores):
    """Mean within-subject OOF score over repeats, and the labels."""
    grouped = scores.groupby("subject_row")
    return (grouped["score"].mean().to_numpy(),
            grouped["y"].first().to_numpy(),
            grouped["score"].mean().index.to_numpy())


# --------------------------------------------------------------------------
# Inference helpers
# --------------------------------------------------------------------------


def delong_variance(y, scores_a, scores_b):
    """Fast DeLong covariance of two correlated AUCs (Sun & Xu 2014).

    **Descriptive only.** Cross-validated scores are dependent -- subjects in one
    fold share a training set and subjects in different folds share 8/9 of theirs
    -- so this CI is anti-conservative by an unknown amount. It is reported
    because readers expect it, and labelled everywhere it appears.
    """
    y = np.asarray(y)
    positive, negative = y == 1, y == 0
    m, n = positive.sum(), negative.sum()
    aucs, v10, v01 = [], [], []
    for scores in (np.asarray(scores_a), np.asarray(scores_b)):
        X, Y = scores[positive], scores[negative]
        # midrank-based structural components
        comparison = (X[:, None] > Y[None, :]) + 0.5 * (X[:, None] == Y[None, :])
        aucs.append(comparison.mean())
        v10.append(comparison.mean(axis=1))
        v01.append(comparison.mean(axis=0))
    S10 = np.cov(np.vstack(v10), ddof=1)
    S01 = np.cov(np.vstack(v01), ddof=1)
    S = S10 / m + S01 / n
    return np.asarray(aucs), np.atleast_2d(S)


def delong_test(y, scores_a, scores_b):
    aucs, S = delong_variance(y, scores_a, scores_b)
    contrast = np.array([1.0, -1.0])
    variance = float(contrast @ S @ contrast)
    if variance <= 0:
        return float(aucs[0] - aucs[1]), np.nan
    z = (aucs[0] - aucs[1]) / np.sqrt(variance)
    return float(aucs[0] - aucs[1]), float(2 * norm.sf(abs(z)))


def paired_bootstrap_delta(y, scores_a, scores_b, n_boot, seed=SEED):
    """Stratified paired bootstrap of dAUC: the same resampled subjects for both
    blocks, so the pairing (not just the marginals) is preserved."""
    rng = np.random.default_rng(seed)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        index = np.concatenate([rng.choice(positive, len(positive), replace=True),
                                rng.choice(negative, len(negative), replace=True)])
        deltas[b] = (roc_auc_score(y[index], scores_a[index])
                     - roc_auc_score(y[index], scores_b[index]))
    return deltas


def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values; nested feature sets on the same
    subjects are positively dependent, so BH is the right family control."""
    p = np.asarray(p, dtype=float)
    keep = ~np.isnan(p)
    adjusted = np.full_like(p, np.nan)
    values = p[keep]
    order = np.argsort(values)
    ranked = values[order] * len(values) / (np.arange(len(values)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(values)
    out[order] = np.clip(ranked, 0, 1)
    adjusted[keep] = out
    return adjusted


def permute_within(labels, strata, rng):
    """Shuffle ``labels`` inside each stratum -- a null that keeps the confound
    composition of each stratum intact."""
    permuted = labels.copy()
    for value in np.unique(strata):
        index = np.flatnonzero(strata == value)
        permuted[index] = rng.permutation(labels[index])
    return permuted


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------


def stage_blocks(features, folds, args, out_dir, keys):
    """Nested CV for every available block; the source of truth for everything else."""
    all_scores, rows = [], []
    for key in keys:
        X, names = features.matrix(key)
        estimator = make_pipeline(key)
        scores = cross_validate(X, features.y, folds, estimator,
                                inner_splits=args.inner_splits, n_jobs=args.n_jobs)
        scores.insert(0, "block", key)
        all_scores.append(scores)
        metrics = repeat_metrics(scores)
        rows.append({"block": key, "n_features": X.shape[1],
                     "auc": metrics["auc"].mean(),
                     "auc_sd_across_repeats": metrics["auc"].std(ddof=1),
                     "balanced_accuracy": metrics["balanced_accuracy"].mean(),
                     "average_precision": metrics["average_precision"].mean(),
                     "median_C": scores["C"].median(), "family": "confirmatory"})
        print(f"  {key:8s} p={X.shape[1]:5d}  AUC={rows[-1]['auc']:.4f} "
              f"(+-{rows[-1]['auc_sd_across_repeats']:.4f} across repeats)")

    # The tree-model guard: if HistGradientBoosting on confounds alone reaches
    # the AUC attributed to symmetry, the claim is dead regardless of the linear
    # model's numbers.
    for key in ("C1", "C1+T+S"):
        if key not in keys:
            continue
        X, _ = features.matrix(key)
        estimator = Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("clf", HistGradientBoostingClassifier(
                                  random_state=SEED))])
        scores = cross_validate(X, features.y, folds, estimator, n_jobs=args.n_jobs,
                                grid=False)
        metrics = repeat_metrics(scores)
        rows.append({"block": f"{key} [HGB guard]", "n_features": X.shape[1],
                     "auc": metrics["auc"].mean(),
                     "auc_sd_across_repeats": metrics["auc"].std(ddof=1),
                     "balanced_accuracy": metrics["balanced_accuracy"].mean(),
                     "average_precision": metrics["average_precision"].mean(),
                     "median_C": np.nan, "family": "baseline guard"})
        print(f"  {key:8s} HGB guard AUC={rows[-1]['auc']:.4f}")

    scores = pd.concat(all_scores, ignore_index=True)
    with gzip.open(os.path.join(out_dir, f"{PREFIX}_cv_scores.csv.gz"), "wt") as handle:
        scores.to_csv(handle, index=False)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, f"{PREFIX}_block_auc.csv"), index=False)
    return scores, table


def stage_permutation(features, args, out_dir, keys):
    """Label-permutation null per block, at ``--perm-repeats`` repeats.

    The observed value it is compared against is recomputed at the *same* number
    of repeats, so the comparison is like-for-like; the 10-repeat AUC in
    `_block_auc.csv` is the separately reported point estimate. Two nulls:
    unrestricted, and restricted within tSNR-decile x age-tertile strata.
    """
    strata = features.strata()
    rng = np.random.default_rng(SEED)
    deciles = pd.qcut(features.table["tsnr_median"], 10, labels=False,
                      duplicates="drop").to_numpy()
    age_tertile = pd.qcut(features.table["age"], 3, labels=False,
                          duplicates="drop").to_numpy()
    restricted_strata = np.asarray([f"{d}_{a}" for d, a in zip(deciles, age_tertile)])

    rows = []
    for key in keys:
        X, _ = features.matrix(key)
        estimator = make_pipeline(key)
        n_perm = args.perm_e if "E" in BLOCK_SPECS[key] else args.permutations

        base_folds = make_folds(strata, args.outer_splits, args.perm_repeats)
        observed = repeat_metrics(cross_validate(
            X, features.y, base_folds, estimator, inner_splits=args.inner_splits,
            n_jobs=args.n_jobs))["auc"].mean()

        for null in ("unrestricted", "restricted"):
            draws = np.empty(n_perm)
            for p in range(n_perm):
                if null == "unrestricted":
                    y = rng.permutation(features.y)
                else:
                    y = permute_within(features.y, restricted_strata, rng)
                # Folds are rebuilt from the permuted labels, so the whole
                # procedure -- stratification included -- is identical under the
                # null. Reusing the observed folds would leak the real labels
                # into the null's partition.
                draws[p] = repeat_metrics(cross_validate(
                    X, y, make_folds(features.strata(y), args.outer_splits,
                                     args.perm_repeats),
                    estimator, inner_splits=args.inner_splits,
                    n_jobs=args.n_jobs))["auc"].mean()
            p_value = (1 + np.sum(draws >= observed)) / (1 + n_perm)
            rows.append({"block": key, "null": null, "n_permutations": n_perm,
                         "observed_auc": observed, "null_mean": draws.mean(),
                         "null_q95": np.quantile(draws, 0.95),
                         "p_value": p_value,
                         "draws": ";".join(f"{d:.6f}" for d in draws)})
            print(f"  {key:8s} {null:12s} observed={observed:.4f} "
                  f"null={draws.mean():.4f} p={p_value:.4g}")

    table = pd.DataFrame(rows)
    table["p_bh"] = bh_fdr(table["p_value"])
    with gzip.open(os.path.join(out_dir, f"{PREFIX}_permutation_null.csv.gz"),
                   "wt") as handle:
        table.to_csv(handle, index=False)
    return table


def stage_increment(features, scores, args, out_dir):
    """dAUC of each confirmatory block over its reference.

    Three quantities per pair, in decreasing trustworthiness: a paired stratified
    bootstrap interval, an increment permutation p-value (the symmetry block's
    rows permuted *within confound-matched strata*, so (sex, C1, T) stay intact
    and only the symmetry-to-subject link is broken), and DeLong, descriptive.
    """
    tsnr = pd.qcut(features.table["tsnr_median"], 3, labels=False,
                   duplicates="drop").to_numpy()
    age = pd.qcut(features.table["age"], 3, labels=False, duplicates="drop").to_numpy()
    matched_strata = np.asarray([f"{s}_{t}_{a}" for s, t, a
                                 in zip(features.y, tsnr, age)])
    strata = features.strata()
    rng = np.random.default_rng(SEED + 1)

    rows = []
    for test_key, reference_key in CONFIRMATORY_INCREMENTS:
        if test_key not in set(scores["block"]) or reference_key not in set(scores["block"]):
            continue
        a, y, _ = pooled(scores[scores["block"] == test_key])
        b, y_b, _ = pooled(scores[scores["block"] == reference_key])
        assert np.array_equal(y, y_b), "the two blocks scored different subjects"

        deltas = paired_bootstrap_delta(y, a, b, args.bootstrap)
        delta_delong, p_delong = delong_test(y, a, b)

        # Increment permutation. Only the columns the test block adds are
        # shuffled; the reference block's columns stay attached to the subject.
        added = tuple(atom for atom in BLOCK_SPECS[test_key]
                      if atom not in BLOCK_SPECS[reference_key])
        p_increment, n_perm = np.nan, 0
        if added:
            X_test, names = features.matrix(test_key)
            X_ref, ref_names = features.matrix(reference_key)
            added_index = np.asarray([i for i, name in enumerate(names)
                                      if name not in set(ref_names)])
            estimator = make_pipeline(test_key)
            perm_folds = make_folds(strata, args.outer_splits, args.perm_repeats)
            observed_test = repeat_metrics(cross_validate(
                X_test, y, perm_folds, estimator, inner_splits=args.inner_splits,
                n_jobs=args.n_jobs))["auc"].mean()
            observed_ref = repeat_metrics(cross_validate(
                X_ref, y, perm_folds, make_pipeline(reference_key),
                inner_splits=args.inner_splits, n_jobs=args.n_jobs))["auc"].mean()
            observed = observed_test - observed_ref

            n_perm = args.perm_e if "E" in added else args.increment_permutations
            draws = np.empty(n_perm)
            for p in range(n_perm):
                shuffled = X_test.copy()
                order = np.arange(len(y))
                for value in np.unique(matched_strata):
                    index = np.flatnonzero(matched_strata == value)
                    order[index] = rng.permutation(index)
                shuffled[:, added_index] = X_test[order][:, added_index]
                draws[p] = repeat_metrics(cross_validate(
                    shuffled, y, perm_folds, estimator,
                    inner_splits=args.inner_splits,
                    n_jobs=args.n_jobs))["auc"].mean() - observed_ref
            p_increment = (1 + np.sum(draws >= observed)) / (1 + n_perm)

        rows.append({
            "block": test_key, "reference": reference_key,
            "delta_auc": float(np.mean(deltas)) if len(deltas) else np.nan,
            "delta_auc_point": delta_delong,
            "ci_lower": float(np.quantile(deltas, 0.025)),
            "ci_upper": float(np.quantile(deltas, 0.975)),
            "p_increment_permutation": p_increment,
            "n_increment_permutations": n_perm,
            "p_delong_descriptive_only": p_delong,
            "primary": (test_key, reference_key) == PRIMARY,
            "family": "confirmatory"})
        print(f"  {test_key:8s} - {reference_key:6s} dAUC={delta_delong:+.4f} "
              f"[{rows[-1]['ci_lower']:+.4f},{rows[-1]['ci_upper']:+.4f}] "
              f"p_perm={p_increment:.4g}")

    table = pd.DataFrame(rows)
    if len(table):
        table["p_bh"] = bh_fdr(table["p_increment_permutation"])
    table.to_csv(os.path.join(out_dir, f"{PREFIX}_increment.csv"), index=False)
    return table


def stage_region(features, folds, args, out_dir):
    """Per-region effects in block N, four outputs of increasing rigour.

    Family-wise control across the 90 correlated regions is a max-statistic
    permutation *within density*: the null is the distribution of
    ``max_i |z_i|`` under 5000 sex shuffles, which respects the correlation
    between regions in a way BH cannot. BH is reported as secondary.
    """
    if "N" not in features.columns:
        print("  block N absent -- skipped")
        return None
    columns = features.columns["N"]
    X = features.table[columns].to_numpy(dtype=float)
    y = features.y

    # (1) CV-averaged standardised ridge coefficients, with sign stability.
    estimator = make_pipeline("N")
    coefficients = []
    for assignment in folds:
        for fold in np.unique(assignment):
            train = np.flatnonzero(assignment != fold)
            search = GridSearchCV(estimator, {"clf__C": C_GRID}, scoring="roc_auc",
                                  cv=StratifiedKFold(args.inner_splits, shuffle=True,
                                                     random_state=SEED),
                                  n_jobs=args.n_jobs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                search.fit(X[train], y[train])
            coefficients.append(search.best_estimator_["clf"].coef_.ravel())
    coefficients = np.vstack(coefficients)
    sign_stability = np.abs(np.mean(np.sign(coefficients), axis=0))

    # (2) Univariate Mann-Whitney, asymptotic: the values live on a 6-point grid
    # (0, 0.2, ..., 1.0 for 5 restarts), so an exact test's assumptions fail.
    rows = []
    for position, column in enumerate(columns):
        values = X[:, position]
        female, male = values[y == 1], values[y == 0]
        if np.ptp(values) == 0:
            statistic, p_value, z = np.nan, 1.0, 0.0
        else:
            statistic, p_value = mannwhitneyu(female, male, alternative="two-sided")
            z = norm.isf(p_value / 2) * np.sign(
                statistic / (len(female) * len(male)) - 0.5)
        effect = (2 * statistic / (len(female) * len(male)) - 1
                  if not np.isnan(statistic) else np.nan)

        # (4) Covariate-adjusted likelihood-ratio test, hand-rolled: does the
        # region add over age/fd/tSNR? Two nested logistic fits, 1 df.
        Z = features.table[list(CONFOUNDS)].to_numpy(dtype=float)
        Z = (Z - Z.mean(0)) / Z.std(0)
        full = np.column_stack([Z, (values - values.mean()) / (values.std() or 1)])
        loglik = []
        for design in (Z, full):
            model = logistic(unpenalised=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(design, y)
            probability = np.clip(model.predict_proba(design)[:, 1], 1e-12, 1 - 1e-12)
            loglik.append(np.sum(y * np.log(probability)
                                 + (1 - y) * np.log(1 - probability)))
        p_lrt = float(chi2.sf(2 * (loglik[1] - loglik[0]), df=1))

        density = int(column.split("_d")[1].split("_")[0])
        node = int(column.rsplit("node", 1)[1])
        rows.append({"column": column, "density": density, "node": node,
                     "label": AAL90_LABELS[node],
                     "coefficient_mean": coefficients[:, position].mean(),
                     "coefficient_sd": coefficients[:, position].std(ddof=1),
                     "sign_stability": sign_stability[position],
                     "rank_biserial": effect, "z": z, "p_univariate": p_value,
                     "p_lrt_adjusted": p_lrt})
    table = pd.DataFrame(rows)

    # (3) Bootstrap CIs at a single fixed C -- retuning per bootstrap makes the
    # coefficients incomparable across resamples.
    fixed_C = float(np.median([
        GridSearchCV(estimator, {"clf__C": C_GRID}, scoring="roc_auc",
                     cv=StratifiedKFold(args.inner_splits, shuffle=True,
                                        random_state=SEED),
                     n_jobs=args.n_jobs).fit(X, y).best_params_["clf__C"]]))
    rng = np.random.default_rng(SEED + 2)
    fixed = make_pipeline("N")
    fixed.set_params(clf__C=fixed_C)
    boot = np.empty((args.region_bootstrap, X.shape[1]))
    for b in range(args.region_bootstrap):
        index = rng.choice(len(y), len(y), replace=True)
        while len(np.unique(y[index])) < 2:
            index = rng.choice(len(y), len(y), replace=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            boot[b] = clone(fixed).fit(X[index], y[index])["clf"].coef_.ravel()
    table["coefficient_ci_lower"] = np.quantile(boot, 0.025, axis=0)
    table["coefficient_ci_upper"] = np.quantile(boot, 0.975, axis=0)
    table["fixed_C"] = fixed_C

    # Max-statistic FWER, within density.
    table["p_fwer_maxstat"] = np.nan
    for density, group in table.groupby("density"):
        positions = [columns.index(c) for c in group["column"]]
        block = X[:, positions]
        rng = np.random.default_rng(SEED + int(density))
        maxima = np.empty(args.region_permutations)
        for p in range(args.region_permutations):
            shuffled = rng.permutation(y)
            z = np.empty(block.shape[1])
            for position in range(block.shape[1]):
                values = block[:, position]
                if np.ptp(values) == 0:
                    z[position] = 0.0
                    continue
                statistic, p_value = mannwhitneyu(values[shuffled == 1],
                                                  values[shuffled == 0],
                                                  alternative="two-sided")
                z[position] = norm.isf(p_value / 2)
            maxima[p] = np.nanmax(np.abs(z))
        observed = np.abs(group["z"].to_numpy())
        table.loc[group.index, "p_fwer_maxstat"] = [
            (1 + np.sum(maxima >= value)) / (1 + args.region_permutations)
            for value in observed]
    table["p_bh_secondary"] = bh_fdr(table["p_univariate"])
    table["family"] = "exploratory (region-level)"
    table.to_csv(os.path.join(out_dir, f"{PREFIX}_region_effects.csv"), index=False)
    surviving = int((table["p_fwer_maxstat"] < 0.05).sum())
    print(f"  {len(table)} region x density effects, {surviving} survive max-stat FWER")
    return table


def stage_confound(features, folds, args, out_dir, keys):
    """The residualisation arm plus the proxy-risk table.

    The proxy-risk numbers are the ones to read first: if block S predicts
    `tsnr_median` as well as it predicts sex, it is a tSNR proxy and no amount of
    covariate adjustment rescues the interpretation.
    """
    rows = []
    for key in keys:
        if key in ("C0", "C1") or "C0" not in BLOCK_SPECS[key]:
            continue
        X, _ = features.matrix(key)
        estimator = make_pipeline(key, residualise=True)
        scores = cross_validate(X, features.y, folds, estimator,
                                inner_splits=args.inner_splits, n_jobs=args.n_jobs)
        metrics = repeat_metrics(scores)
        rows.append({"analysis": "residualised", "block": key, "target": "sex",
                     "score": metrics["auc"].mean(), "metric": "auc",
                     "note": "lower bound: tSNR is itself sex-associated"})
        print(f"  residualised {key:8s} AUC={metrics['auc'].mean():.4f}")

    # Proxy risk: predict each covariate from each symmetry block, same folds.
    for key in ("H", "S", "N", "T"):
        if key not in keys:
            continue
        X, _ = features.matrix(key)
        for covariate in CONFOUNDS + ("mean_abs_r",):
            if covariate not in features.table.columns:
                continue
            target = features.table[covariate].to_numpy(dtype=float)
            r2 = []
            for assignment in folds[:args.proxy_repeats]:
                predicted = np.empty(len(target))
                for fold in np.unique(assignment):
                    train = np.flatnonzero(assignment != fold)
                    test = np.flatnonzero(assignment == fold)
                    model = Pipeline([
                        ("var", VarianceThreshold(0.0)),
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                        ("reg", Ridge(alpha=1.0))]).fit(X[train], target[train])
                    predicted[test] = model.predict(X[test])
                r2.append(1 - np.sum((target - predicted) ** 2)
                          / np.sum((target - target.mean()) ** 2))
            rows.append({"analysis": "proxy_risk", "block": key, "target": covariate,
                         "score": float(np.mean(r2)), "metric": "out_of_fold_r2",
                         "note": "high r2 means the block is a proxy for this covariate"})
            print(f"  proxy {key:4s} -> {covariate:12s} R2={np.mean(r2):+.4f}")

    table = pd.DataFrame(rows)
    table["family"] = "confound sensitivity"
    table.to_csv(os.path.join(out_dir, f"{PREFIX}_confound_check.csv"), index=False)
    return table


def stage_matching(features, args, out_dir, keys):
    """tSNR-matched 1:1 subsamples -- the design-based arbiter.

    Power cost is stated in the output: SE(AUC) roughly doubles the distance from
    0.5 it can resolve, so a null in the matched sample is **not** evidence
    against a real effect. A preserved point estimate with a wider interval is
    the reading that supports the claim.
    """
    tsnr = features.table["tsnr_median"].to_numpy(dtype=float)
    caliper = 0.2 * tsnr.std(ddof=1)
    female, male = np.flatnonzero(features.y == 1), np.flatnonzero(features.y == 0)
    fd = features.table["fd_mean"].to_numpy(dtype=float)
    mean_r = features.table["mean_abs_r"].to_numpy(dtype=float)
    rng = np.random.default_rng(SEED + 3)

    rows = []
    for scheme in ("tsnr", "tsnr+fd+meanfc"):
        for replicate in range(args.matching_replicates):
            cost = np.abs(tsnr[female][:, None] - tsnr[male][None, :])
            forbidden = cost > caliper
            if scheme != "tsnr":
                for values in (fd, mean_r):
                    scale = 0.2 * values.std(ddof=1)
                    forbidden |= np.abs(values[female][:, None]
                                        - values[male][None, :]) > scale
            # Randomised tie-breaking, so the result does not hinge on one
            # matched set; the jitter is far below the caliper.
            jitter = rng.uniform(0, 1e-6, size=cost.shape)
            penalised = np.where(forbidden, 1e6, cost + jitter)
            left, right = linear_sum_assignment(penalised)
            keep = penalised[left, right] < 1e6
            index = np.concatenate([female[left[keep]], male[right[keep]]])

            for key in keys:
                if key not in ("C1+T", "C1+T+N", "C1+T+S", "N", "S", "H"):
                    continue
                X, _ = features.matrix(key)
                y = features.y[index]
                strata = features.strata()[index]
                sub_folds = make_folds(strata, args.outer_splits,
                                       args.matching_repeats,
                                       seed=SEED + 100 * replicate)
                scores = cross_validate(X[index], y, sub_folds, make_pipeline(key),
                                        inner_splits=args.inner_splits,
                                        n_jobs=args.n_jobs)
                rows.append({"scheme": scheme, "replicate": replicate,
                             "block": key, "n_matched": len(index),
                             "abs_tsnr_difference": float(np.mean(
                                 np.abs(tsnr[female[left[keep]]]
                                        - tsnr[male[right[keep]]]))),
                             "auc": repeat_metrics(scores)["auc"].mean()})
        matched = pd.DataFrame(rows)
        matched = matched[matched["scheme"] == scheme]
        for key, group in matched.groupby("block"):
            print(f"  {scheme:14s} {key:8s} n={group['n_matched'].iloc[0]} "
                  f"AUC={group['auc'].mean():.4f} "
                  f"(sd over replicates {group['auc'].std(ddof=1):.4f})")

    table = pd.DataFrame(rows)
    table["family"] = "confound sensitivity (matched)"
    table["note"] = ("SE(AUC) is larger here by construction; a null is not "
                     "evidence against an effect")
    table.to_csv(os.path.join(out_dir, f"{PREFIX}_matching.csv"), index=False)
    return table


def stage_leakage(features, scores, args, out_dir, keys):
    """Bound the sibling leakage without HCP Family_ID.

    MZ twins are same-sex, so a test subject whose co-twin is in training is
    handed its label: systematic upward bias, not extra variance. Over-grouping
    can only remove *more* train/test information than the truth requires, so the
    grouped AUC is a lower bound and the ungrouped one an upper bound -- the
    headline is that interval, and the sweep deliberately overshoots any
    plausible sibling count.
    """
    edges = features.edges.astype(float)
    centred = edges - edges.mean(axis=0, keepdims=True)
    centred /= np.linalg.norm(centred, axis=1, keepdims=True)
    similarity = centred @ centred.T
    np.fill_diagonal(similarity, -np.inf)
    r_max = similarity.max(axis=1)
    neighbour = similarity.argmax(axis=1)

    pd.DataFrame({"subject_row": np.arange(features.n),
                  "r_max": r_max,
                  "neighbour_same_sex": features.y == features.y[neighbour]}).to_csv(
        os.path.join(out_dir, f"{PREFIX}_leakage_similarity.csv"), index=False)
    counts = {f"n_above_{t}": int((r_max > t).sum())
              for t in (0.3, 0.4, 0.5, 0.6, 0.7)}
    print(f"  edge-vector similarity: {counts}")

    # Pseudo-families: connected components of the thresholded similarity graph,
    # with the threshold chosen so that a target number of subjects is grouped.
    import networkx as nx
    finite = similarity.copy()
    np.fill_diagonal(finite, -1.0)

    def components_at(threshold):
        graph = nx.Graph()
        graph.add_nodes_from(range(features.n))
        rows_i, rows_j = np.where(np.triu(finite, 1) > threshold)
        graph.add_edges_from(zip(rows_i.tolist(), rows_j.tolist()))
        groups = np.arange(features.n)
        for component in nx.connected_components(graph):
            members = sorted(component)
            for member in members:
                groups[member] = members[0]

        grouped = sum(len(c) for c in nx.connected_components(graph) if len(c) > 1)
        return groups, grouped

    rows = []
    thresholds = sorted(np.unique(np.triu(finite, 1)))[::-1]
    for target in args.leakage_targets:
        if target == 0:
            groups, grouped, threshold = np.arange(features.n), 0, np.inf
        else:
            # Walk down the observed similarities until the target is reached;
            # the exact threshold is data-dependent and is reported.
            threshold, groups, grouped = np.inf, np.arange(features.n), 0
            for candidate in thresholds[::max(1, len(thresholds) // 4000)]:
                groups, grouped = components_at(candidate)
                threshold = candidate
                if grouped >= target:
                    break
        for key in keys:
            if key not in ("C1+T", "C1+T+N", "C1+T+S", "N", "E"):
                continue
            X, _ = features.matrix(key)
            splitter = StratifiedGroupKFold(n_splits=args.outer_splits,
                                            shuffle=True, random_state=SEED)
            assignment = np.empty(features.n, dtype=int)
            for fold, (_, test) in enumerate(
                    splitter.split(X, features.y, groups=groups)):
                assignment[test] = fold
            grouped_scores = cross_validate(
                X, features.y, [assignment], make_pipeline(key),
                inner_splits=args.inner_splits, n_jobs=args.n_jobs)
            rows.append({"block": key, "target_grouped": target,
                         "n_grouped": grouped, "threshold": float(threshold),
                         "auc": repeat_metrics(grouped_scores)["auc"].mean()})
            print(f"  grouped t={threshold:.3f} ({grouped} subjects) {key:8s} "
                  f"AUC={rows[-1]['auc']:.4f}")
    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir, f"{PREFIX}_leakage_curve.csv"), index=False)

    # Direct evidence: does similarity to one's own training fold predict the
    # signed out-of-fold score?
    direct = []
    for (block, repeat), group in scores.groupby(["block", "repeat"]):
        assignment = np.full(features.n, -1)
        assignment[group["subject_row"].to_numpy()] = group["fold"].to_numpy()
        mean_similarity = np.empty(len(group))
        for position, (row, fold) in enumerate(zip(group["subject_row"],
                                                   group["fold"])):
            train = np.flatnonzero((assignment != fold) & (assignment >= 0))
            same = train[features.y[train] == features.y[row]]
            mean_similarity[position] = finite[row, same].mean() if len(same) else np.nan
        signed = group["score"].to_numpy() * np.where(group["y"] == 1, 1, -1)
        rho, p_value = spearmanr(mean_similarity, signed, nan_policy="omit")
        direct.append({"block": block, "repeat": repeat, "spearman_rho": rho,
                       "p_value": p_value})
    pd.DataFrame(direct).groupby("block").mean().reset_index().to_csv(
        os.path.join(out_dir, f"{PREFIX}_leakage_direct.csv"), index=False)
    return counts


# --------------------------------------------------------------------------


def check_pca(features, args):
    """Verify the block-E PCA is lossless: at a fixed C the two pipelines must
    give the same decision function up to numerical precision."""
    X, _ = features.matrix("E")
    y = features.y
    train, test = np.arange(0, features.n, 2), np.arange(1, features.n, 2)
    scores = []
    for pca in (False, True):
        pipeline = make_pipeline("E", pca=pca)
        pipeline.set_params(clf__C=1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(X[train], y[train])
        scores.append(pipeline.decision_function(X[test]))
    difference = np.max(np.abs(scores[0] - scores[1]))
    relative = difference / scores[0].std(ddof=1)
    correlation = np.corrcoef(*scores)[0, 1]
    print(f"PCA losslessness: max |difference| = {difference:.3e} "
          f"({relative:.2e} of the score sd), r = {correlation:.10f}, "
          f"AUC {roc_auc_score(y[test], scores[0]):.4f} vs "
          f"{roc_auc_score(y[test], scores[1]):.4f}")
    assert relative < 1e-3, (
        "the block-E PCA is not behaving as a lossless rotation; check the "
        "logistic solver tolerance before trusting any block-E number")
    return difference, correlation


def write_metadata(features, args, out_dir, keys):
    def commit_of(path):
        try:
            return subprocess.run(["git", "log", "-1", "--format=%H", "--", path],
                                  cwd=PROJECT_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except subprocess.CalledProcessError:
            return None

    def digest(path):
        if not os.path.exists(path):
            return None
        hasher = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    import sklearn
    import scipy
    inputs = [f"{PREFIX}_features_subject.csv", f"{PREFIX}_features_edges.npy",
              f"{PREFIX}_feature_manifest.csv"]
    metadata = {
        "prereg_file": PREREG,
        "prereg_commit": commit_of(PREREG),
        "head_commit": commit_of("."),
        "quick": args.quick,
        "shuffle_labels": args.shuffle_labels,
        "seed": SEED,
        "blocks_scored": keys,
        "n_subjects": int(features.n),
        "n_female": int(features.y.sum()),
        "outer_splits": args.outer_splits, "n_repeats": args.repeats,
        "inner_splits": args.inner_splits,
        "permutations": args.permutations, "permutations_E": args.perm_e,
        "bootstrap": args.bootstrap,
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                     "python": sys.version.split()[0]},
        "input_sha256": {name: digest(os.path.join(args.results_dir, name))
                         for name in inputs},
    }
    path = os.path.join(out_dir, f"{PREFIX}_run_metadata.json")
    with open(path, "w") as handle:
        json.dump(metadata, handle, indent=2)
    print(f"wrote {os.path.relpath(path, PROJECT_ROOT)}")


ALL_STAGES = ("blocks", "increment", "permutation", "region", "confound",
              "matching", "leakage")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--stages", nargs="*", default=list(ALL_STAGES),
                        choices=list(ALL_STAGES))
    parser.add_argument("--blocks", nargs="*", default=None,
                        help="restrict to these block keys")
    parser.add_argument("--quick", action="store_true",
                        help="cheap end-to-end pass; NOT a confirmatory run")
    parser.add_argument("--shuffle-labels", action="store_true",
                        help="negative control: every block must land at AUC ~ 0.5")
    parser.add_argument("--check-pca", action="store_true")
    parser.add_argument("--outer-splits", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--inner-splits", type=int, default=5)
    parser.add_argument("--perm-repeats", type=int, default=2)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--perm-e", type=int, default=200)
    parser.add_argument("--increment-permutations", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--region-bootstrap", type=int, default=1000)
    parser.add_argument("--region-permutations", type=int, default=5000)
    parser.add_argument("--matching-replicates", type=int, default=50)
    parser.add_argument("--matching-repeats", type=int, default=2)
    parser.add_argument("--proxy-repeats", type=int, default=2)
    parser.add_argument("--leakage-targets", nargs="*", type=int,
                        default=[0, 50, 100, 200, 400])
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()

    if args.quick:
        args.repeats, args.permutations, args.perm_e = 2, 20, 10
        args.increment_permutations, args.bootstrap = 20, 200
        args.region_bootstrap, args.region_permutations = 100, 200
        args.matching_replicates, args.matching_repeats = 3, 1
        args.leakage_targets = [0, 100]
    if args.n_jobs is None:
        args.n_jobs = available_cores(reserve=1)

    results_dir = os.path.join(PROJECT_ROOT, args.results_dir)
    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    args.results_dir = results_dir

    features = Features(results_dir)
    if args.shuffle_labels:
        # The negative control shuffles the labels *once*, before anything else,
        # so every stage sees the same shuffled outcome.
        features.y = np.random.default_rng(SEED).permutation(features.y)
        print("labels shuffled -- this is the negative control, not a result")

    keys = args.blocks or list(BLOCK_SPECS)
    missing = [key for key in keys if not features.available(key)]
    keys = [key for key in keys if features.available(key)]
    if missing:
        print(f"skipping {missing}: their feature columns are absent "
              "(the searches are not scored yet)")
    print(f"{features.n} subjects, {features.y.sum()} F / "
          f"{(1 - features.y).sum()} M; blocks: {keys}")
    print(f"{args.n_jobs} jobs, {args.repeats} repeats x {args.outer_splits} folds"
          + (" [QUICK]" if args.quick else ""))

    if args.check_pca:
        check_pca(features, args)

    folds = make_folds(features.strata(), args.outer_splits, args.repeats)
    scores = None
    if "blocks" in args.stages:
        print("\n== blocks")
        scores, _ = stage_blocks(features, folds, args, out_dir, keys)
    else:
        path = os.path.join(out_dir, f"{PREFIX}_cv_scores.csv.gz")
        if os.path.exists(path):
            scores = pd.read_csv(path)

    if "increment" in args.stages and scores is not None:
        print("\n== increment")
        stage_increment(features, scores, args, out_dir)
    if "permutation" in args.stages:
        print("\n== permutation null")
        stage_permutation(features, args, out_dir, keys)
    if "region" in args.stages:
        print("\n== region effects")
        stage_region(features, folds, args, out_dir)
    if "confound" in args.stages:
        print("\n== confounds")
        stage_confound(features, folds, args, out_dir, keys)
    if "matching" in args.stages:
        print("\n== matched subsamples")
        stage_matching(features, args, out_dir, keys)
    if "leakage" in args.stages and scores is not None:
        print("\n== leakage")
        stage_leakage(features, scores, args, out_dir, keys)

    write_metadata(features, args, out_dir, keys)


if __name__ == "__main__":
    main()
