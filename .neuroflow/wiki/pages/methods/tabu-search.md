---
type: method
key: tabu, tabu_centrality
sources: [taillard1991robust, glover1989tabu, paul2010]
code: src/tabu/
status: in progress (started 2026-07-31)
---

# Tabu search for approximate graph symmetry

Robust taboo search ([[taillard1991robust]]) over the same swap neighbourhood the simulated
annealing methods use, in two arms: plain **TS** (`tabu`) and centrality-guided **SGTS**
(`tabu_centrality`), mirroring SA/SGSA and GA/SGGA. Task card: `compute-10`.

## The algorithm as implemented

State is a permutation `p`. Each iteration scans the full swap neighbourhood, `n(n-1)/2`
candidates, each costed in O(1) from a maintained delta matrix (formulas in [[paul2010]],
implemented in `src/tabu/delta.py`). A swap `(r,s)` just made is forbidden for a tenure drawn
uniformly from `[tenure_lo·n, tenure_hi·n]`; Taillard's default is `[0.9n, 1.1n]` and both
ends are tuned here. Move selection follows the three rules of [[paul2010]] §4. Restarts from
fresh random permutations, best kept.

## Departures from the published algorithm, and why

1. **Flow and distance are the same matrix.** Our objective is
   `‖A − PAP^T‖²_F = 2‖A‖²_F − 2 tr(A P A P^T)`, a QAP with `B = A`, so the identity is a
   global optimum with value 0. Stock Ro-TS would find it at once. We therefore keep the SA
   constraint `F(P) ≤ n−2`, which bars the identity and nothing else — see
   `src/annealing/sprime.py` for why that keeps the S' denominator strictly positive.
   The same degeneracy is why off-the-shelf graph matchers are not usable here: scipy's FAQ
   returns the identity on our instances (measured 2026-07-30).
2. **Moves are ranked on S', not on the raw QAP cost.** The delta matrix tracks
   `D = ‖A − PAP^T‖²_F` exactly; the fixed-point count changes by an O(1) rule (the four-case
   check in `src/annealing/sa.py:check_fp`), so the candidate
   `S' = D / (n(n−1) − F(F−1))` is still O(1) per neighbour and a full scan stays O(n²).
3. **Guidance restricts the candidate list.** SGTS scans only the `candidate_fraction` of
   swaps with the highest centrality similarity, using the similarity matrix already built
   for SGSA (`M[i,j] = (|c_i − c_j| + β)^{-1}`). This is the tabu analogue of SGSA's biased
   proposal, and it is also cheaper than a full scan.
4. **No long-term memory.** Taillard's diversification and Glover's intensification memories
   are omitted; the comparison targets the standard short-term variant.

## Budget

Iteration count is a freely tuned hyperparameter, not matched to SA's evaluated-move count
(decision 2026-07-31, see `reasoning/general.json`). Runtime is reported alongside the score.

Independent random starts inside one search call are fixed at 4, not tuned, matching SA's
hard-coded `runs=4` (`run_annealing.py:83`, `scripts/hyperopt_sa.py:56`) so the per-run budget
is comparable across methods. This is a different quantity from the 5 recorded runs every
method gets on each test graph, which the runners still expose as `--restarts`.

SA needs `runs=4` for a second reason that does *not* apply here: SGSA is run best-of-four
centralities, so unguided SA would otherwise search on a quarter of the budget. SGTS instead
tunes a single `centrality_type` as one more categorical hyperparameter, so both tabu arms do
equal work per run and there is no 4× asymmetry to compensate.

## Fixed points

`mfp = n-2` inside the search and the V1 `F > n/2` rejection at tuning, both unchanged from
every other method (decision 2026-07-31, `reasoning/general.json` entry 16).

Left unconstrained, TS collapses onto the easy solution: a single transposition of two twin
nodes has `D = 0` over a denominator of `4n-6`, so `S' = 0` exactly, and the trivial local
automorphism is a global optimum of the reported metric. Measured on the n=20 training graphs,
TS exceeded `n/2` fixed points on 6 of 12 against SA's 0 of 12 -- e.g. `ER_nNodes20_density15`
at `F = 18`, `S' = 0.0000`, a near-identity permutation that solves nothing. Every method in the
study had to be kept out of this corner; SA's biased moves and cooling schedule were tuned
against it, and a full-neighbourhood greedy scan walks straight in.

A noticeable share of the tuning signal at n=20 therefore goes on avoiding the degenerate
region. That is the intended effect, and exempting TS would tune it on an easier objective than
the methods it is compared against. Evaluation applies no rejection.

## Hyperparameters

`hyperparameters/tabu_hyperopt_sprime/` and `hyperparameters/tabu_centrality_hyperopt_sprime/`,
written by `scripts/hyperopt_tabu.py` with the same protocol as every other method:
`--metric sprime`, 500 sequential trials, stratified batches, median pruner, shared Optuna
journal under `runs/optuna/`.
