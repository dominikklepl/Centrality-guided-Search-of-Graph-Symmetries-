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

PSO existed in V1 but was unreported and untuned; it is tuned and reported in V2.
ACO also existed in V1 and is **dropped** from V2 — V1 did not report it and no
reviewer asked for it. `src/aco/`, `run_aco.py` and `run_aco_centrality.py` stay in
the tree but are not tuned, run or collected.

## Setup

```bash
pip install -r requirements.txt
```

Key dependencies: NumPy, NetworkX, SciPy, Optuna, PyTorch, PyTorch Geometric, Click,
Pandas. (MLflow was removed in the V2 revision; Optuna writes to journal files under
`runs/optuna/`.)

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
python scripts/generate_graphs.py --split training --samples 3   --overwrite
python scripts/generate_graphs.py --split test     --samples 100 --overwrite
python scripts/generate_graphs.py --split test     --verify       # hashes vs manifest
```

Generates BA (Barabási–Albert), ER (Erdős–Rényi), and LRM (Lateral Random Model)
graphs at sizes 20/50/100 nodes and 15%/40% densities → `data/training/` and
`data/test/`, with a `manifest.json` recording every file's SHA-256. Seeds are
derived per graph from `(split, family, n, density, rewiring, i)`, so the two
splits cannot collide and `--samples` is extensible.

`scripts/generate_training_data.py` is the V1 generator and now **refuses to
run** — it has no connectivity filter, no derived seeds and no manifest.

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
- **`src/aco/`** — ACO. Not part of the reported set in V2 (see above); left in the tree unused.
- **`src/de/`** — Differential evolution over the same continuous relaxation as PSO; `de_centrality.py` is the guided arm. Added for R4.2.
- **`src/tabu/`** — Robust taboo search (Taillard 1991) over SA's swap neighbourhood. `delta.py` holds the O(1) delta evaluation, `tabu.py` the plain arm, `tabu_centrality.py` the guided arm (SGTS), which restricts the candidate list to the most centrality-similar swaps. Moves are ranked on S', not the raw QAP cost, and `F <= n-2` is enforced throughout — with `B = A` the identity is a global optimum of the raw cost, which is also why off-the-shelf graph matchers are unusable here (R2.5).
- **`src/qsa/opt.py`** — Frank-Wolfe algorithm on doubly stochastic matrix relaxation; rounds to permutation via Hungarian algorithm.
- **`src/basin/opt.py`** — BASIN. Bilinear low-rank factorisation of the relaxed permutation (embedding dim `m`), optimised by gradient descent with fixed-point, L2-embedding (`lambda_l2`) and orthogonality (`lambda_ortho`) penalties; rounded to a permutation by taking the best of three roundings under S' -- Hungarian, greedy argmax, and Hungarian with the diagonal forbidden (see compute-09).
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
