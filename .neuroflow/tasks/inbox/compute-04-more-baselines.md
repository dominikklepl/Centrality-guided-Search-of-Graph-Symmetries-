---
id: compute-04
title: Add optimisation baselines beyond QSA/SA/random
reviewers: [R2.5, R4.2]
type: experiment
effort: medium
---

R4.2 asks for Differential Evolution, Tabu Search, Memetic algorithms or similar.
R2.5 asks specifically for graph-matching and assignment-relaxation methods, and for
BASIN to be positioned against them.

**Free win:** `src/pso/` and `src/aco/` (plus centrality-guided variants) are fully
implemented with runners and tuned hyperparameters, but were never run into
`results/combined_results.csv`. That is four extra metaheuristic baselines for the cost
of compute alone:

```bash
python run_pso.py --all
python run_pso_centrality.py --all
python run_aco.py --all
python run_aco_centrality.py --all
```

For graph matching, a scipy `quadratic_assignment` (Faq / 2-opt) baseline is cheap.
If some comparisons stay out of scope, justify why the chosen baselines represent the
state of the art (the reviewer explicitly allows this).

---

**Split, 2026-07-31:** the Tabu Search half of R4.2 moved to `compute-10`, which builds a
plain and a centrality-guided arm from Taillard's robust taboo search. DE, PSO and ACO stay
here (all six arms tuned, `runs/optuna/`); the graph-matching part of R2.5 also stays here,
answered by the measured degeneracy of scipy FAQ rather than by a new method.
