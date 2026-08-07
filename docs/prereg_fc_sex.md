# Pre-registration: does approximate-symmetry structure of functional connectomes carry sex information?

Written **before any out-of-fold score was computed** on the HCP functional data.
`scripts/fc_sex_prediction.py` records this file's git commit hash in
`results/fc_sex_symmetry_run_metadata.json`; a run whose metadata points at a
commit later than the first scored run is not a confirmatory run.

Companion to `docs/selection_protocol.md` (which governs the synthetic V2
searches) and to the symmetry-recovery question, which is answered by
`scripts/hemispheric_alignment.py` alone and needs none of this machinery.

## Data

1046 HCP resting-state subjects, `data/real/hcp/{sub_id}/aal116_01.parquet`,
1200 TRs, single run, first 90 AAL parcels (cerebellum and vermis dropped:
poor HCP coverage, and pi_LR is defined on the interleaved AAL90 ordering).
Graphs: `scripts/prepare_hcp_graphs.py`, plain Pearson, thresholded on **|r|**,
MST-seeded to connectivity, at densities **5 / 10 / 15 / 40%** — the same ladder
as the structural set, so the two modalities are read on one axis.

**Inclusion: all 1046.** `qc_pass` in `info.csv` is exactly
`tsnr_median >= 30` and is sex-confounded (70.6% of F pass against 44.3% of M),
so filtering on it would build a two-thirds-female sample and discard sex-linked
variance. `tsnr_median` and `fd_mean` are carried as covariates; a tSNR-matched
subsample is the design-based arbiter (below).

Labels: `sex` from `info.csv` (F 574 / M 472). Positive class = F.

Search arms scored: TS and SGTS-A, each at fp <= 0.25n and at **fp = 0**. The
two fixed-point arms are never pooled — under fp = 0 the homologue-rate support
differs structurally, because 22 nodes can be self-mapped in the other arm.

## Feature blocks

Per (subject, density, arm, method) the 5 restart rows reduce to
`sprime_median` (**primary**; `min` of 5 is a biased order statistic whose bias
depends on the subject's landscape), `sprime_best`, `sprime_sd` (across-restart
spread is the only feature carrying landscape ruggedness), `sprime_ratio_best`,
`fixed_points_mean` (capped arm only), and the restart *means* of
`homologue_rate`, `cross_hemisphere_rate`, `involution_rate`, `cayley_norm`.

| Block | p | Contents |
|---|---|---|
| C0 | 3 | `age`, `fd_mean`, `tsnr_median` |
| C1 | 7 | C0 + mean/sd/skew/kurtosis of the 4005 Fisher-z edges. **C1 is the baseline**, not C0: global FC is a known sex correlate *and* it decides which edges survive a fixed-density threshold. |
| T | ~32 | Per density: clustering, transitivity, characteristic path length, global efficiency, degree variance, assortativity, Louvain Q, `mst_edge_fraction`. |
| H | 4 | `S_prime_LR` per density — the hemispheric cost, no search needed. |
| S | ~136 | The reduced search features, 4 densities x 2 arms x 2 methods. Sub-blocks `S_cost` / `S_align`. |
| N | 360 | Per density x node, the fraction of restarts in which node *i* mapped to its homologue (`*_node_agreement_subject.csv`). Primary configuration **SGTS-A, fp = 0**; the other three method x arm combinations are sensitivity runs, not extra columns. |
| E | 4005 | Fisher-z FC edges — the published-standard sex classifier. Expected to dominate; stated here before running. |

**Block T is confirmatory, not a sensitivity.** Every symmetry metric is a
function of the same binarised graph whose clustering, path length and modularity
already predict sex in the literature. Without the T-adjusted increment,
"hemispheric symmetry predicts sex" is indistinguishable from "network
integration predicts sex".

## Primary hypothesis

**`AUC(C1+T+N) > AUC(C1+T)`**, i.e. the per-region homotopic-agreement block adds
information over confounds plus graph topology. Declared secondary:
`AUC(C1+T+S) > AUC(C1+T)`. Everything stratified by density, arm or method is a
separate, labelled **exploratory** family.

## Model

One estimator for every block, so pooled scores are comparable: a `Pipeline` of
`VarianceThreshold(0.0)` (drops `fixed_points` in the fp = 0 arm) -> median
imputation -> `StandardScaler` -> optional confound residualiser ->
`LogisticRegression(penalty="l2")`, `C` over `logspace(-4, 4, 17)`.

Ridge, not lasso: features are strongly collinear across densities and arms, and
L1 would pick an arbitrary member per fold and destroy the region-level
interpretation. Elastic net on S and N is a secondary "which metrics/regions"
answer only. For block E a fold-internal unwhitened `PCA(n_components=None)` is a
**lossless** rotation under an L2 penalty and cuts 4005 -> <= 840 columns with an
identical fitted decision function (asserted numerically). One
`HistGradientBoostingClassifier` on C1 and C1+S exists solely to protect the
baseline: if a tree model on confounds alone reaches the AUC attributed to
symmetry, the claim is dead.

## Validation

Nested, repeated, stratified: outer 10-fold x 10 repeats, stratified on
`sex x tSNR tertile x age tertile`; inner `StratifiedKFold(5)` tuning `C` on
ROC-AUC. **Identical fold assignments across every block** — that is what makes
the paired tests valid. Within each repeat, out-of-fold decision values are
z-scored within fold, pooled, and one AUC computed per repeat; the primary metric
is the mean over repeats, and the across-repeat sd is labelled *CV-partition
instability, not a standard error*. Nesting is not optional: a single-loop
tuned-on-everything AUC is optimistic by ~0.01-0.02, exactly the size of the
increments claimed.

AUC is primary (comparable to the literature's sex-classification AUCs);
balanced accuracy and average precision are reported alongside, because a 0.58
AUC with no usable operating point should not be called "classification".

## Inference

- **vs chance**: full-pipeline label permutation, P = 1000 (P = 200 for E), the
  permutation statistic computed by an identical procedure at `n_repeats = 2` and
  compared against the 2-repeat observed value; the 10-repeat AUC is reported
  separately as the point estimate. Two nulls — unrestricted, and restricted
  within tSNR-decile x age-tertile strata.
- **increment over C1+T**: paired stratified bootstrap of dAUC (B = 2000) for the
  interval, plus an **increment permutation test** for the p-value: permute the
  symmetry block's subject rows *within confound-matched strata*, leaving
  `(sex, C1, T)` intact, and refit the whole nested CV.
- **DeLong** on pooled out-of-fold scores is reported as **descriptive only**,
  labelled as not accounting for cross-validation dependence.
- **Multiplicity**: two pre-split families. Confirmatory (~16 tests: chance per
  block + increment of H/S/N/E/T over C1+T) under **BH at q = 0.05** — BH not
  Bonferroni, since nested feature sets on the same subjects are positively
  dependent. Everything by density/arm/method is exploratory and labelled so.

## Confounds

Three approaches, all reported, none allowed to be "the" answer:

1. covariates as extra features (primary; an upper bound on adjusted signal);
2. train-fold-fitted residualisation (a lower bound — tSNR is itself
   sex-associated, so this over-corrects);
3. confound-matched subsampling (the design-based arbiter): 1:1 optimal matching
   on `|d tsnr_median|` via `linear_sum_assignment` with a 0.2-SD caliper,
   repeated 50 times with randomised tie-breaking; a second set also calipers
   `fd_mean` and mean FC. Power cost stated up front — SE(AUC) rises from ~0.017
   at n = 1046 to ~0.027 at n = 418, so a null in the matched sample is **not**
   evidence against a real effect; a preserved point estimate with a wider CI is.

A **proxy-risk table** predicts each covariate *from* each symmetry block by the
same CV, so a reader can see directly whether block S is a tSNR proxy.

Named limitation: **brain size is unmeasured**. Sex differences in intracranial
volume -> parcel size -> parcel SNR -> edge weights -> which edges survive a
fixed-density threshold. If `FS_IntraCranial_Vol` becomes available it belongs in
C1; otherwise it is a stated limitation.

## Sibling leakage

HCP `Family_ID` is Restricted Data and absent here. MZ twins are same-sex, so a
test subject whose co-twin is in training is handed its label — systematic upward
bias, not extra variance. The headline is therefore an **interval**, not a point:

1. subject x subject correlation of the Fisher-z edge vectors *after removing the
   group-mean edge vector*, giving each subject an `r_max` and nearest neighbour.
   Counts above thresholds only; no attempt to name twins.
2. **Leakage-sensitivity curve** (the main deliverable): threshold that
   similarity at *t*, take connected components as pseudo-families, rerun the
   primary pipeline under `StratifiedGroupKFold`, sweeping *t* so that
   0/50/100/200/400 subjects are grouped — deliberately overshooting any
   plausible sibling count. Over-grouping can only remove more train/test
   information than the truth requires, so **grouped AUC is a lower bound and
   ungrouped an upper bound**.
3. per test subject, mean similarity to its own training fold, Spearman-correlated
   with the signed out-of-fold score: direct evidence of leakage if present.

The permutation null itself destroys family structure, so its p-value is
conditional on no relatedness; the sensitivity curve is the stated mitigation.

## Region-level interpretation (block N)

Four outputs of increasing rigour: CV-averaged standardised ridge coefficients
with sign-stability across the 100 outer fits (descriptive, not p-values);
bootstrap CIs refit at a **single fixed `C`** (retuning per bootstrap makes
coefficients incomparable); per-node univariate Mann-Whitney with rank-biserial
effect size, asymptotic because the values live on a 6-point grid so an exact
test is wrong; and a covariate-adjusted likelihood-ratio test. Family-wise
control across the 90 correlated regions is a **max-statistic permutation**
(5000 permutations of sex, null distribution of `max_i |z_i|`) — primary; BH-FDR
secondary.

## Deliverables

`results/fc_sex_symmetry_*`: `_features_subject.csv`, `_features_edges.npy` +
index/column CSVs, `_feature_manifest.csv` (audit trail for every block
definition), `_cv_scores.csv.gz` (long, per repeat x fold x subject — the source
of truth), `_block_auc.csv`, `_increment.csv`, `_permutation_null.csv.gz`,
`_region_effects.csv`, `_confound_check.csv`, `_matching.csv`, `_leakage*.csv`,
`_run_metadata.json` (git commit, seeds, library versions, input SHA-256s).

## Falsification

The analysis is set up to be able to return a null, and the pilot says it may:
sex effects on simple FC summaries are small (mean edge r AUC 0.383, homotopic
edge r AUC 0.528 n.s., S'(pi_LR) AUC 0.434-0.466). Declared in advance:

- a label-shuffled run must give AUC ~ 0.5 for every block;
- block E must reproduce the literature's ~0.85-0.95 AUC for FC-based sex
  classification — the sanity check that the feature table and label join are
  correct at all;
- if `AUC(C1+T+N) - AUC(C1+T)` is not positive under BH, the reported conclusion
  is that symmetry structure adds nothing to topology for sex, and it is reported
  with the same prominence as a positive result would have been.

## Amendments

**2026-08-07, before any symmetry block was scored** (blocks S and N did not yet
exist -- the FC searches were still running):

1. **Solver tolerance.** `LogisticRegression` runs at `tol = 1e-6`,
   `max_iter = 20000`, not the sklearn defaults. At `tol = 1e-4` the block-E PCA
   equivalence check failed spuriously -- max |difference| 0.46 on a decision
   function of sd 6.6 -- because lbfgs stopped early in two different coordinate
   systems; at `1e-6` the same comparison is `1e-4` (1.6e-5 of the score sd), so
   the rotation is exact and the residual is arithmetic. `--check-pca` now
   asserts a relative difference below `1e-3` and refuses to proceed otherwise.
   This is an implementation detail of the declared estimator, not a change of it.
2. **Disclosed diagnostic score.** That check is a single even/odd 50/50 split at
   fixed `C = 1`, not the CV protocol, and it yielded **AUC 0.853** for block E.
   It is reported here because it *is* an out-of-fold number: it is the
   pre-declared sanity check that the feature table and label join are correct
   (the falsification section asks for 0.85-0.95), and it touches no symmetry
   block.
3. **Stratification of the permutation null.** The composite stratification label
   is built from the *outcome being split on*, so the null's folds are stratified
   on the permuted labels. Pairing a permuted label with a stratum that already
   encoded the true one put real sex back into the fold structure; it was caught
   by strata of 4 subjects instead of ~58 and fixed before any null was recorded.

## Data handling

HCP timeseries and `info.csv` are non-public human data. Everything stays on
local disk and umbriel; nothing goes to any external service, and no subject
identifiers appear in figures or in shared artifacts.
