---
id: compute-10
title: Tabu search baseline (TS) and its guided arm (SGTS)
reviewers: [R4.2, R2.5]
type: experiment
effort: large
blocks: [analysis-01, admin-01, text-03]
status: in progress, started 2026-07-31
---

## What the reviewers asked

R4.2 names Differential Evolution, **Tabu Search** and memetic algorithms as metaheuristics
that should be compared against. R2.5 asks for graph-matching and assignment-relaxation
methods, with BASIN positioned against them. `compute-04` covers the rest of that list; this
card covers tabu search only.

## Why tabu search and not an off-the-shelf graph matcher

Our objective is a quadratic assignment problem in which the flow and distance matrices are
the *same* matrix:

    ||A - PAP^T||_F^2 = 2||A||_F^2 - 2 tr(A P A P^T)

so `P = I` is a global optimum with objective 0. Every solver written for graph matching
therefore collapses onto the identity. Measured on 2026-07-30: scipy's `quadratic_assignment`
with the FAQ method and `maximize=True` returns the identity permutation on an ER n=50 d=15
graph (S = 0, 25 of 50 fixed points); its 2-opt method returns S = 0.1649 against our SA's
0.132. Umeyama's spectral assignment returns the identity analytically. This is the substance
of the reply to R2.5.

Tabu search does not have that problem, because it searches the same swap neighbourhood SA
searches and can therefore inherit SA's constraint `F(P) <= n-2`, which bars the identity and
nothing else (`src/annealing/sprime.py` derives why that keeps the S' denominator positive).
It is the only method on the reviewers' list that maps onto our search space without being
degenerate, which is exactly the point worth making in the response letter.

## Two arms

- **TS** (`tabu`) — plain robust taboo search.
- **SGTS** (`tabu_centrality`) — the same search with the candidate list restricted to the
  most centrality-similar swaps, mirroring SA/SGSA and GA/SGGA.

Decision on 2026-07-31 (Dominik): build both, and let the iteration count be a freely tuned
hyperparameter rather than pinning it to SA's evaluated-move count; report runtime alongside.

## Algorithm and provenance

Robust taboo search of Taillard (1991), cited as `taillard1991robust`; tabu search itself
cited as `glover1989tabu`. The implementation follows the published descriptions — Taillard's
own reference code is served over HTTP from `mistic.heig-vd.ch`, which was unreachable from
both the workstation and umbriel on 2026-07-31 — with the delta-evaluation formulas taken
from Paul (2010) equations (3) and (4), which are stated for a symmetric matrix with a null
diagonal, i.e. our case. See `literature/README.md` and the module header of
`src/tabu/tabu.py`, which carries the acknowledgement and the URL of Taillard's code.

## Three departures from stock Ro-TS

1. **F = D = A.** The identity is optimal for the raw QAP cost, so `F(P) <= n-2` is enforced
   throughout, as in SA.
2. **Moves are ranked on S', not on the raw cost.** The delta matrix tracks
   `D = ||A - PAP^T||_F^2` exactly; for each candidate swap both `dD` (delta matrix) and `dF`
   (the O(1) four-case check of `sa.py:check_fp`) are known, so the candidate S' costs O(1)
   per neighbour and a full neighbourhood scan stays O(n^2).
3. **The `F > n/2` rejection stays inside tuning** (`hc.objective_score_from_perm`).
   Evaluation never applies it — fixed points can be genuine and S' already normalises.

## Budget

Iterations are freely tuned; runtime is reported alongside. Independent random starts inside
one search call are fixed at `runs=4`, matching SA, and are not the same thing as the 5
recorded runs per test graph (`--restarts`). SGTS tunes a single `centrality_type` rather than
running best-of-four as SGSA does, so the two tabu arms are already budget-symmetric.

## Acceptance

- `tests/test_tabu.py` passes: delta matrix exact against brute force (integer `dD`, no
  tolerance), returned S' equal to a from-scratch recomputation, `F <= n-2` throughout, and
  SGTS with `candidate_fraction=1.0` under constant centrality reducing to plain TS.
- Two Optuna studies (`--metric sprime`, 500 sequential trials) finish and write
  `hyperparameters/tabu_hyperopt_sprime/` and `hyperparameters/tabu_centrality_hyperopt_sprime/`.
- Test-set runs land in `solutions_v2/` without touching any existing tree.
- Manuscript text only after the numbers exist.
