# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research project comparing metaheuristic optimization algorithms for finding approximate graph symmetries (automorphisms). The core problem is finding a permutation **π** that minimizes the symmetry score:

$$S(A) = \|A - PAP^T\|_F^2 / n(n-1)$$

where A is the adjacency matrix and P is the corresponding permutation matrix. The
paper reports the fixed-point-normalised variant

$$S'(A,P) = \|A - PAP^T\|_F^2 / (n(n-1) - F(F-1)), \quad F = \mathrm{tr}(P)$$

**Methods reported in V1** (the seven columns of `results/combined_results.csv`):
Simulated Annealing (SA) and its centrality-guided variant SGSA, Genetic Algorithm
(GA) and SGGA (`ga_cg`), Quadratic Symmetry Approximation (QSA), BASIN, and a random
baseline.

**Baselines added for the V2 revision**, answering R4.2 (more metaheuristics) and R2.5
(graph matching / assignment relaxations). Each has a plain and a centrality-guided arm,
the same ablation SA/SGSA and GA/SGGA already carry:

| Method | Code | Entry points | Task card |
|---|---|---|---|
| PSO / SGPSO | `src/pso/` | `run_pso.py`, `run_pso_centrality.py` | compute-04 |
| DE / SGDE | `src/de/` | `run_de.py`, `run_de_centrality.py` | compute-04 |
| TS / SGTS | `src/tabu/` | `run_tabu.py`, `run_tabu_centrality.py` | compute-10 |
| SGTS-A | `src/tabu/hybrid.py` | `run_tabu_hybrid.py` | compute-11 |

**SGTS-A** is a third arm rather than a fourth baseline: a taboo search that
picks its guidance per instance instead of per corpus. One pull of a multi-armed
bandit is one restart -- fresh random init, so rewards are stationary and
textbook UCB1 applies -- over four arms (`plain`, two bias strengths, one mask
fraction), selected on the S' each restart returns. It exists because the optimal
`bias_strength` has *opposite signs across families*, so a single tuned scalar
measures the composition of `data/training/` rather than a property of the
method. The adopted static SGTS config is `guidance_mode='both'`,
`candidate_fraction` 0.9967, `bias_strength` 0.0722 (v7 corpus, i.e. with the MMM
in training) -- guidance is *on* but faint: the mask keeps 99.7% of the candidate
swaps and the bias is two orders of magnitude below the per-family optima, which
is what a single scalar tuned across families that disagree on its sign looks
like. (Under the earlier gen6 corpus the same search returned mask 0.96 / bias
0.011, i.e. both channels effectively off.)

Everything about it is defended by **equal total budget**: `runs * iterations`,
never equal restarts, asserted in `hybrid_tabu(budget=...)` and again in the
runner, because racing over four configurations is otherwise best-of-four with
extra steps. The measured result (`results/hybrid_equal_budget_probe.txt`,
2026-08-05, 90000 iterations per graph for every method) is that it tracks the
best guided arm on MMM and plain TS on BA/ER without being told the family, and
*beats* the best static guided config on MMM d=0.40 (−0.065 vs −0.039 median S')
because it selects the mask arm there, which no `bias_strength` can reach.

PSO existed in V1 but was unreported and untuned; it is tuned and reported in V2.
ACO also existed in V1 and is dropped from V2 — V1 did not report it and no
reviewer asked for it. `src/aco/` and its runners were removed from the tree.

## Setup

**uv is the environment** since 2026-08-08. `pyproject.toml` declares the bounds and
`uv.lock` pins the exact resolution — that lock file is the reproducibility artifact and
is what the response letter can point at.

```bash
uv sync --extra dev        # creates/updates .venv from uv.lock
uv run python run_tabu.py --all
```

On the cluster use `uv sync --frozen` so a stale lock fails loudly instead of
re-resolving. The PBS scripts still `source .venv/bin/activate`, which works unchanged —
uv puts the venv in the project directory.

`requirements.txt` is now a **generated export**, not the source of truth. Regenerate it
with `uv export --no-hashes --no-dev -o requirements.txt` after any dependency change;
never hand-edit it.

Key dependencies: NumPy, NetworkX, SciPy, scikit-learn, Optuna, PyTorch (BASIN only),
python-igraph (BLISS), nilearn (AAL centroids and Yeo network labels), pyarrow (HCP
parquet), Click, Pandas. **PyTorch Geometric was dropped** in the migration — nothing
imported it. (MLflow was removed earlier in the V2 revision; Optuna writes to journal
files under `runs/optuna/`.)

## Running Algorithms

Each algorithm has a `run_*.py` entry point. Hyperparameters are loaded automatically from `hyperparameters/{algorithm}_hyperopt/best_params.pkl`.

```bash
# Run on all test graphs
python run_annealing_centrality.py --all

# Run with custom parameters
python run_annealing_centrality.py --steps 30000 --restarts 5 --graph-type BA

# Other algorithms follow the same pattern
python run_genetic_centrality.py --all
python run_qsa.py --all
python run_basin.py --all
```

## Hyperparameter Optimization

```bash
# One method, the adopted V2 convention: tune against S', one vote per graph
python scripts/hyperopt_basin.py --metric sprime --weighting graph --trials 500 \
    --storage runs/optuna/basin_sprime_graph.journal --study-name basin_optimization

# On the cluster, which is where the 500-trial searches actually run
qsub -v METHOD=basin,METRIC=sprime,TRIALS=500 pbs/hyperopt.pbs
```

`--metric`, `--weighting` and the journal plumbing live in
`scripts/hyperopt_common.py`, so every search enumerates the training graphs in the
same order and handles the fixed-point collapse the same way.

**Feasibility.** A solution is degenerate when `F > COLLAPSE_FRACTION * n` and
`D > 0`. `COLLAPSE_FRACTION` is **0.25** since 2026-08-04 (was `n/2`), chosen off
the measured regime -- max `F/n` is 0.200 for SA/SGSA, 0.050 for QSA, 0.020 for
SGQSA, while plain TS averages 0.151 and pins seven training graphs at exactly
`n/2`. It is defined once, in `src/utils/objective`, and imported by
`scripts/hyperopt_common`.

It is enforced two ways. **In the search space** wherever the method has a cap on
`tr(P)`: `annealing`, `robust_tabu` and the GA fitness are all given
`max_fixed_points(n) = floor(0.25n)`, in tuning *and* at evaluation, so the
optimiser never spends budget on an answer that would be discarded. **As a
constraint on the sampler** for the rest (`--feasibility constraint`, the default):
each graph contributes a hinge violation `max(0, (F - 0.25n) / n)`, the trial's
constraint is the **maximum** over graphs (a mean cannot see one catastrophic
collapse among sixty), recorded after every batch so a pruned trial still reports
whether it was collapsing, and handed to `TPESampler(constraints_func=...)`. The
objective value stays the honest S' even for a collapsed solution. The older
behaviour -- replacing the score with `REJECT_SCORE = 1000.0` -- is still reachable
as `--feasibility reject`, but it puts a cliff in the response surface that TPE
models badly: the tabu searches converged to configurations sitting just under it
with the guidance effectively switched off.

What is **search-only** is the *rejection* -- no returned solution is thrown out
at evaluation for its fixed-point count, because fixed points can be genuine and S'
already normalises for them. The in-search cap is not a filter but part of what the
method is, so it applies in both stages; this is a change against V1, which ran SA
at `fp = n-2`, and the response letter has to say so.

**Weighting.** `graph` is the macro-average, one vote per graph; `pairs` weights by
`n(n-1)`, the micro-average of the reported metric. Both were run to completion for
SA, SGSA, QSA and BASIN and compared on the test set (paired Wilcoxon over 4358
matched graphs, 2026-07-31): `graph` wins on per-graph win rate for every method,
`pairs` helps BASIN only at n=100 and costs it ~8% at n=20. **`graph` is adopted**
and is the default of `pbs/hyperopt.pbs`.

**Where the parameters live.** The adopted V2 configuration of each method sits in
`hyperparameters/{algorithm}_hyperopt/best_params.pkl`, which is what every runner
loads when `SYM_PARAMS_SUFFIX` is unset. The V1 values that produced the published
results are archived byte-identically in
`hyperparameters/superseded/{algorithm}_hyperopt_v1/`. A non-default metric or
weighting writes to a suffixed directory instead and can never overwrite the adopted
set.

## Data Generation

```bash
# The two adopted splits, verbatim. The training flags are not defaults --
# the training grid is a deliberate subset (see the recomposition below).
python scripts/generate_graphs.py --split training --samples 3 --overwrite \
    --rewirings 10 30 --mmm-sizes 100 --perturbations 4 16
python scripts/generate_graphs.py --split test     --samples 100 --overwrite
python scripts/generate_graphs.py --split test     --verify       # hashes vs manifest
```

Generates BA (Barabási–Albert), ER (Erdős–Rényi), LRM (Lateral Random Model) and
MMM (Modular Mirror Model) graphs at sizes 20/50/100 nodes and 15%/40%
densities → `data/training/` and `data/test/`, with a `manifest.json` recording
every file's SHA-256. Seeds are derived per graph from
`(split, family, n, density, rewiring, i)`, so the two splits cannot collide and
`--samples` is extensible. Anything under the split's directory that the
manifest does not list is **deleted** under `--overwrite`, because
`hyperopt_common.load_graphs()` walks the directory rather than reading the
manifest, and a stale cell would silently rejoin the tuning corpus.

**The MMM is the fourth family** (generator v6, 2026-08-05), added because the
guided/unguided ablation had no instance on which guidance could be shown to work
at all. Plain TS already solves LRM `rew0` exactly, so there is no headroom there;
BA and ER have no planted orbit, so every guided arm loses. The MMM has both — a
modular base on `n/2` nodes, mirrored, joined by lateral edges, then perturbed by
`pert` degree-preserving double-edge swaps, with the planted `σ(i) = i + n/2`.
`src/data/modular_mirror.py`; `MMM_MODULES = 4` and `MMM_LATERAL_DENSITY = 0.85`
are constants, not axes. `pert` is the difficulty axis and occupies the same
slot as LRM's `rew` (one column in `collect_results.py`, never pooled -- every
table stratifies by family first). Verified on the adopted split: `pert0` gives
`S'(half-swap) = 0.00000` on all 400 test graphs at both sizes, the axis is
monotone (n=100: 0 / 0.0061 / 0.0122 / 0.0226), and every cell is connected.

**The training set was recomposed** at the same time. LRM keeps only `rew10` and
`rew30` (`rew1`/`rew3` under the v5 labelling) -- `rew0` is solved exactly by TS, QSA and BASIN so it contributes no
gradient to anything but SA, and `rew2` is redundant beside `rew1`/`rew3` -- and
MMM enters at n=100, `pert` 4 and 16. `pert0` is test-only for the same reason
`rew0` is. Net size is 72 graphs in 24 cells, roughly unchanged, so the
500-trial searches cost what they did. n=50 is deliberately kept in the LRM
grid: guidance strength scales with n, so dropping the small size would bias
every guided arm's tuning upward. **This invalidates all twelve V2 hyperparameter
searches** -- they are tuned against a corpus that no longer exists -- and it is
a change against V1 that the response letter must disclose. The test set only
gains MMM; its BA, ER and LRM cells are byte-identical.

`scripts/generate_training_data.py` is the V1 generator and now **refuses to
run** — it has no connectivity filter, no derived seeds and no manifest.

**`rew` is a percentage of the LRM's edges** (generator v7, 2026-08-09), grid
`0 / 10 / 20 / 30`, `k = max(1, round(rew/100 * m))` with `m` from the unrewired
LRM at the same seed. A percentage is scale-free where a count is not: n=50 and
n=100 now give the same S' at the same label (0.0261 vs 0.0269 at rew10,
d=0.15), which a fixed `k` cannot do.

v5 read the label as a **count** of edges, and that made the family useless
rather than merely easy: at k=1..3 the planted half-swap costs exactly `D = 8k`,
i.e. S' = 0.0008/0.0016/0.0024 at n=100, and **six of the nine reported methods
returned that value on every LRM graph**. An axis every method solves optimally
ranks nothing — which is what made BASIN look destroyed in the V2 tables: it was
not outperformed on LRM, LRM had stopped being a test.

The grid comes from measurement, not taste. V1's stored test graphs, scored with
plain TS at the adopted V2 parameters (2026-08-09), put V1's `rew1/2/3` at
roughly **10/20/30 percent of the edges** — 23x to 75x harder in S' than v5's
`rew1/2/3` — so v7 makes the LRM cells comparable to the published V1 numbers
again. The *operator* was never the difference: both vintages call
`sample_rewired_lateral_random_model` (remove a random edge, add a random
non-edge), exactly the published Pidnebesna model.

New axis, median S' of the planted half-swap (rew0 is exactly 0 everywhere):
n=50 d0.15 `0 / 0.0261 / 0.0506 / 0.0661`, n=50 d0.40 `0 / 0.0694 / 0.1208 /
0.1633`, n=100 d0.15 `0 / 0.0269 / 0.0471 / 0.0693`, n=100 d0.40 `0 / 0.0727 /
0.1261 / 0.1703`. **Every LRM cell of both splits changes**; BA, ER and MMM are
byte-identical. Filenames carry the percentage (`..._rew10.p`), so the two
vintages cannot be confused on disk. This **invalidates every tuning search and
every synthetic result produced before 2026-08-09** — all of them were deleted
rather than superseded, and the searches restarted from scratch; the V1
hyperparameters remain archived under `hyperparameters/superseded/`, the V2
gen5/gen6 ones under `hyperparameters/superseded_gen6/` and
`runs/optuna/superseded_gen6/`. The response letter must disclose the
reinterpretation.

The MMM stays in **both** splits through this change. The v7 LRM does give
guidance headroom, but modestly and only at rew10 (bias cuts TS's median S' by
22%); the MMM remains the only family where guidance is decisive, driving S' to
exactly 0 where plain TS does not (0.0136 -> 0.0000 at pert4). Dropping it from
training would tune the guided arms on a corpus where guidance barely matters,
which is the hole it was added to fill.

**Every graph is connected** (generator v4). An approximate automorphism of a
disconnected graph is not the quantity the paper measures: isolated nodes are
interchangeable at zero structural cost, so they hand the search free symmetry.
Two generator-correct mechanisms produced the disconnected graphs — ER at
n=20, d=0.15 sits on the connectivity threshold `ln(20)/20 = 0.1498`, and LRM's
base is an ER(n/2, d) so its d=0.15 cells sit just above `ln(25)/25 = 0.129`.
Rejection sampling redraws only a rejected graph (`derive_seed(..., attempt)`),
so 8.3% of training and 8.5% of test moved and the rest are byte-identical to
v3. **The V1 test set had the same population** (81/1092, 7.4%), so this is a
change against the published results and the response letter must say so. It
costs the LRM nothing: the half-swap `σ(i) = i + n/2` is an automorphism of
every LRM regardless of lateral edges, verified as S' = 0 on all 200 rew0 test
graphs.

## Real Connectomes (task card compute-02, reviewers R2.4 / R3 / R4.1)

Two datasets, one parcellation (AAL90, hemispheres interleaved, so
`π_LR = [1,0,3,2,…]` and `hemisphere(i) = i % 2`):

| Set | n subjects | Source | Prepared by | Graph sets |
|---|---|---|---|---|
| SC | 88 | released structural connectomes | `scripts/prepare_real_graphs.py` | 5/10/15/40% + OMSTk2/4/7/15 |
| FC | 1046 | HCP resting-state AAL116 timeseries, `data/real/hcp/` | `scripts/prepare_hcp_graphs.py` | 5/10/15/40% |

Both ladders are **MST-seeded** at an exact edge count, so every graph is
connected -- isolated nodes are interchangeable at zero structural cost, i.e.
free symmetry. FC is plain Pearson on the raw parcel series, thresholded on
**|r|**, so an edge means "strong coupling of either sign"; the negative share of
retained edges is 18/33/40/51% at 5/10/15/40% and is a standing diagnostic.
`--signed` writes the sensitivity set. All 1046 subjects are kept: `qc_pass` is
exactly `tsnr_median >= 30` and is sex-confounded (70.6% F vs 44.3% M), so
filtering on it would build a two-thirds-female sample; tSNR and `fd_mean` are
covariates instead (`subject_covariates.csv`).

**Two fixed-point arms, four solution trees.** `S' = D/(n(n-1) - F(F-1))` rewards
fixed points, so a solution that freezes 22 of 90 nodes only has to explain the
other 68 -- and on FC that route wins at every density, which hides the
hemispheric question. The `fp = 0` arm (`--max-fixed-points 0`, derangements only)
asks it directly. The trees must stay separate because `is_already_processed()`
keys on the output filename: `solutions_real_v2{,_fp0}` for SC and
`solutions_real_fc{,_fp0}` for FC. The two arms are never pooled in one
narrative.

```bash
bash pbs/submit_real_ts.sh --go     # SC, capped arm
bash pbs/submit_real_fc.sh --go     # FC both arms + SC fp=0 (6 jobs)

python scripts/hemispheric_alignment.py --graph-type FC \
    --graphs-dir data/real/graphs/FC --solutions-dir solutions_real_fc \
    --prefix hcp_fc
```

`pbs/run_real_sc.pbs` takes `GRAPHTYPE`, `OUTDIR`, `DENSITY`, `EXTRA`. It
deliberately does **not** pass `--all`: the runners do `if args.all:
args.graph_type = None`, so `--all --graph-type FC` sweeps every type under
`SYM_TEST_DIR` and an FC job re-runs the SC set into the FC tree.

`hemispheric_alignment.py` writes `{prefix}_{runs,summary,node_agreement,
node_agreement_subject}.csv`. The per-subject node file is the only source of
per-(subject, node) homotopy and is what block N of the sex classification reads.

**Sex classification from symmetry structure** (FC only) is pre-registered in
`docs/prereg_fc_sex.md`, committed before any out-of-fold score is computed;
`scripts/fc_sex_prediction.py` records that commit in its run metadata. Two
steps, and they run on different machines:

```bash
python scripts/fc_features.py                          # workstation, ~20 s
rsync results/fc_sex_symmetry_features_* umbriel-external:.../results/
qsub -v QUICK=1           pbs/run_fc_sex.pbs           # smoke
qsub -v SHUFFLE=1,QUICK=1 pbs/run_fc_sex.pbs           # must give ~0.5
qsub                      pbs/run_fc_sex.pbs           # confirmatory
```

The feature table is built on the workstation because it needs the parquet
timeseries, and those are deliberately not on the cluster -- the derived table is
20 MB against ~1 GB of raw human data -- so `run_fc_sex.pbs` defaults to
`SKIPFEAT=1`. Blocks S and N exist only after `hemispheric_alignment.py` has
written `results/hcp_fc{,_fp0}_*.csv`, so the order is score -> rebuild the table
-> re-upload; the script prints which blocks it is skipping and why.

`blocks` must be the first stage of any run: every other stage reads
`_cv_scores.csv.gz`. HCP timeseries and `info.csv` are non-public human data:
local disk and umbriel only, and every subject-level FC artifact under
`results/` is gitignored by name because `results/` is otherwise tracked.

## Result Aggregation and Analysis

```bash
python scripts/collect_results.py          # aggregates to results/combined_results.csv
Rscript -e "rmarkdown::render('analyse.Rmd')"  # statistical analysis + figures
```

## Architecture

### `src/` — Algorithm Implementations

- **`src/annealing/sa_eigenvector_two_step.py`** — SA with centrality guidance (`SymmetryAproximator` extends `Annealer`). Logarithmic cooling, biased swap moves using eigenvector/betweenness/degree/clustering similarity matrix.
- **`src/genetic_algorithm/`** — Islands-model GA. `Individual`, `Population`, `Fitness` classes. Centrality biases mutation toward swapping nodes with similar centrality values.
- **`src/pso/`** — PSO. Continuous relaxation + greedy argmax to get a discrete permutation; `pso_centrality.py` adds a velocity term pulling toward centrality-similar assignments.
- **`src/de/`** — Differential evolution over the same continuous relaxation as PSO; `de_centrality.py` is the guided arm. Added for R4.2.
- **`src/tabu/`** — Robust taboo search (Taillard 1991) over SA's swap neighbourhood. `delta.py` holds the O(1) delta evaluation, `tabu.py` the plain arm, `tabu_centrality.py` the guided arm (SGTS), which restricts the candidate list to the most centrality-similar swaps. Moves are ranked on S', not the raw QAP cost, and `F <= n-2` is enforced throughout — with `B = A` the identity is a global optimum of the raw cost, which is also why off-the-shelf graph matchers are unusable here (R2.5). `hybrid.py` is SGTS-A: it replaces the *allocation schedule* over restarts, not the search, so `guidance` and `bias` stay per-call arguments of `robust_tabu` and the three arms cannot drift apart. Two policies, one hyperparameter each — `racing` (explore `r0_frac` of the restarts, then all to the leader by best observed S') and `ucb1`. `centrality_type="all"` is refused there: a matrix that changes per pull is a second per-pull axis the bandit cannot separate from the arm.
- **`src/data/modular_mirror.py`** — the MMM generator. `sample_modular_mirror(n, num_modules, mean_density, lateral_density, perturbations, seed)` returns `(A, sigma)`; the split stores only `A`, since `sigma` is regenerable from the seed and a stored planted answer would be a leak.
- **`src/qsa/opt.py`** — Frank-Wolfe algorithm on doubly stochastic matrix relaxation; rounds to permutation via Hungarian algorithm.
- **`src/basin/opt.py`** — BASIN. Bilinear low-rank factorisation of the relaxed permutation (embedding dim `m`), optimised by gradient descent with fixed-point, L2-embedding (`lambda_l2`) and orthogonality (`lambda_ortho`) penalties; rounded to a permutation by taking the best of three roundings under S' -- Hungarian, greedy argmax, and Hungarian with the diagonal forbidden (see compute-09). Its tuning budget is
  `SYM_BASIN_MAX_ITER`, **4000 since 2026-08-09** (was 10000): BASIN is the long
  pole of the v7 restart, and 4000 is still twice V1's *deployed* 2000 and —
  unlike V1 — is the same number in the search and at evaluation.

  **`m` stays in the tuner and the adopted form is a ratio, `m = 13.25n`**
  (2026-09-08). Four 500-trial searches on the v7 corpus decided it, on
  `best_value`: integer log-sampled over [100, 5000] 0.123546, ratio `13.2463n`
  **0.123716 (adopted)**, ratio `36.06n` 0.123776, `m = n` 0.128771 — `m = n` is
  the worst by 4%. The ratio was adopted over the marginally better integer
  because a constant width is not scale-free: `m = 2007` is `0.4n` at the
  4941-node power grid, i.e. inside the rank floor, and the 0.0002 gap is inside
  the top-ten plateau. The adopted configuration has `lambda_ortho =
  centrality_loss_weight = 0`, so **the reported arm is plain BASIN and three of
  R3's named ablation components are moot by construction**; the ratio-anchored
  ablation (44000 rows) leaves only the doubly-stochastic projection, the
  fixed-point penalty (as *feasibility*, not as ΔS′) and `m < n` load-bearing.

  **The embedding magnitude penalty is gone entirely** (2026-09-24, DH's reply to
  R3): `forward()` row-normalises S and T, so the score matrix is invariant to the
  scale of any row and `lambda_l2` constrained a quantity the model cannot see --
  under Adam it acted as an implicit learning-rate schedule, not as a capacity
  regulariser. The adopted weight was already 0, so removal is numerically
  identity for every reported result. V1 tuned it nonzero; that code is
  `src/grass/opt.py` at tag `v1-submission`, which is where a V1 reproduction has
  to start. `no_l2` is gone from `scripts/basin_ablation.py` with it.
- **`src/utils/experiment_utils.py`** — Shared utilities: `get_all_test_files()`, `is_already_processed()`, `save_permutation_result()`, `collect_results_for_file()`.

### Results Storage (`solutions/`)

```
solutions/{algorithm}/{graph_type}/
├── Permutations/{name}_sim{N}.csv   # per-run permutations + scores
├── {name}.p                         # combined pickle
└── {algorithm}_time_{name}.csv      # timing metrics
```

Permutation CSVs contain columns: `Run, Value, Fixed_Points, Node_0, ..., Node_N`.

### Key Implementation Details

**Fixed-points penalty**: Energy is modified to penalize permutations where many nodes map to themselves: `E *= (n(n-1) - old_fp*(old_fp-1)) / (n(n-1) - new_fp*(new_fp-1))`

**Centrality similarity matrix**: `M[i,j] = (|centrality[i] - centrality[j]| + beta)^-1` — used to bias moves toward swapping structurally similar nodes.

**Parallel processing**: All `run_*.py` scripts use `multiprocessing` and skip already-processed graphs (`is_already_processed()`). Worker count comes from `available_cores()` (see below), not `cpu_count() - 1`.

**Experiment tracking**: Optuna journal files under `runs/optuna/`. MLflow was removed
in the V2 revision -- several processes can append to one journal, which is what the
32-core cluster searches need.

**Parallelism on the cluster**: use `available_cores()` from `src/utils/cluster.py`, not
`cpu_count()`. PBS advertises 32 `ncpus` per umbriel node while the OS exposes 64 logical
cores and no cpuset, so `cpu_count()` overshoots by 2-8x inside a job.
