# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research project comparing metaheuristic optimization algorithms for finding approximate graph symmetries (automorphisms). The core problem is finding a permutation **π** that minimizes the symmetry score:

$$S(A) = \|A - PAP^T\|_F^2 / n(n-1)$$

where A is the adjacency matrix and P is the corresponding permutation matrix.

Algorithms compared: Simulated Annealing (SA), Genetic Algorithm (GA), Particle Swarm Optimization (PSO), Ant Colony Optimization (ACO), Quadratic Symmetry Approximation (QSA), and BASIN — each with and without centrality-guided variants.

## Setup

```bash
pip install -r requirements.txt
```

Key dependencies: NumPy, NetworkX, SciPy, Optuna, MLflow, PyTorch, PyTorch Geometric, Click, Pandas.

## Running Algorithms

Each algorithm has a `run_*.py` entry point. Hyperparameters are loaded automatically from `hyperparameters/{algorithm}_hyperopt/best_params.pkl`.

```bash
# Run on all test graphs
python run_annealing_centrality.py --all

# Run with custom parameters
python run_annealing_centrality.py --steps 30000 --restarts 5 --graph-type BA

# Other algorithms follow the same pattern
python run_genetic_centrality.py --all
python run_pso_centrality.py --all
python run_qsa.py --all
python run_basin.py --all
```

## Hyperparameter Optimization

```bash
python scripts/hyperopt_sa_centrality.py   # uses Optuna + MLflow tracking
```

Best params saved to `hyperparameters/{algorithm}_hyperopt/best_params.pkl`.

## Data Generation

```bash
python scripts/generate_training_data.py
```

Generates BA (Barabási–Albert), ER (Erdős–Rényi), and LRM (Lateral Random Model) graphs at sizes 20/50/100 nodes and 15%/40% densities → `data/training/` and `data/test/`.

## Result Aggregation and Analysis

```bash
python scripts/collect_results.py          # aggregates to results/combined_results.csv
Rscript -e "rmarkdown::render('analyse.Rmd')"  # statistical analysis + figures
```

## Architecture

### `src/` — Algorithm Implementations

- **`src/annealing/sa_eigenvector_two_step.py`** — SA with centrality guidance (`SymmetryAproximator` extends `Annealer`). Logarithmic cooling, biased swap moves using eigenvector/betweenness/degree/clustering similarity matrix.
- **`src/genetic_algorithm/`** — Islands-model GA. `Individual`, `Population`, `Fitness` classes. Centrality biases mutation toward swapping nodes with similar centrality values.
- **`src/pso/pso_centrality.py`** — PSO with extra velocity term for centrality similarity. Continuous relaxation + greedy argmax to get discrete permutation.
- **`src/aco/aco_centrality.py`** — ACO where pheromone matrix is initialized/biased by centrality similarity.
- **`src/qsa/opt.py`** — Frank-Wolfe algorithm on doubly stochastic matrix relaxation; rounds to permutation via Hungarian algorithm.
- **`src/basin/opt.py`** — BASIN. Bilinear low-rank factorisation of the relaxed permutation (embedding dim `m`), optimised by gradient descent with fixed-point, L2-embedding (`lambda_l2`) and orthogonality (`lambda_ortho`) penalties; rounded to a permutation via Hungarian assignment (`eval_mode`).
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

**Parallel processing**: All `run_*.py` scripts use `multiprocessing` with `cpu_count() - 1` workers and skip already-processed graphs (`is_already_processed()`).

**Experiment tracking**: MLflow logs hyperparameter search runs to `mlruns/`.
