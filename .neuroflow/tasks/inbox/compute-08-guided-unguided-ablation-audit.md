---
id: compute-08
title: Audit every guided/unguided pair for non-guidance differences
reviewers: [R2.3, R2.5]
type: experiment
effort: medium
blocks: [analysis-01, text-12, text-13]
status: in progress 2026-07-30
---

## Requirement (Dominik, 2026-07-30)

Three-layer consistency, decided in discussion:

1. **Reporting** — S'(A,P) everywhere.
2. **Shared layers** — the Optuna tuning objective and the evaluation are S' for
   every method.
3. **Internals** — each algorithm keeps whatever objective and fixed-point
   handling it was designed with (BASIN's soft penalty, QSA's none, the
   annealing and GA families' hard rejection). This is *not* an inconsistency.

The one thing that must hold: **a guided variant may differ from its unguided
counterpart only in the centrality guidance.** Anything else -- search budget,
selection, feasible set, restart count -- is a confound and makes the ablation
uninterpretable.

## Point 1 -- GA vs SGGA feasible set: CLOSED, no change needed

V1 already gave both variants an identical `fix_points > n/2` rejection
(`fitness.py:48-51` and `genetic_nocg.py:41-43` at `f72fcfa~1`). Commit
`f72fcfa`, which replaced the bound with a smooth `adjusted_diff` and `n-2`,
was based on a wrong reading and has been fully reverted in `b75de63`. Details
and retraction in text-13.

Kept from that commit: the shared `max_fixed_points()` helper (one place to
check that both variants use the same bound), the `SYM_GA_MFP` override, and
the `NUM_TASKS` task sharding.

## Point 2 -- other GA/SGGA differences: CLOSED

Exhaustive diff of the two fitnesses and the two mutation operators:

| Difference | Verdict |
|---|---|
| Guided vs uniform mutation operator | This *is* the treatment |
| `10*same_vertices` term in the fitness | This *is* the treatment |
| `- mdiff / n*(n-1)/2` rescaling in the guided fitness | Harmless -- monotone, and comparisons are always within a variant, so it cannot reorder candidates. It only sets the implicit weight against the guidance term |
| Print statement in `genetic.py:80` uses a leaked loop variable | Cosmetic, log-only |
| Restart budget | Was 10 (SGGA) vs 5 (GA); now 5 for both |

Everything else is shared code (`population.py`, `individual.py`, the islands
driver) or identical constants (`N=90, k=10, PCX=0.1, PMUT=0.15, steps=100`).
Note both variants take a plain uniform mutation 10 % of the time
(`population.py:79`) -- shared, so not a confound.

The `mdiff` scaling also matches the manuscript exactly:
`approx_sym_ga_ann.tex:389` reads `f(P)=\frac{n-1}{2n}D(P)+10C(P)
=\frac{(n-1)^2}{2}\mathcal{S}(A,P)+10C(P)`, which is what Python computes, and
the equivalence is algebraically correct. Already inside `\new{}`.

## Point 3 -- SA vs SGSA search budget: FIXED (`8a21c88`)

`run_annealing_centrality.py:80` hardcodes `centrality_type="all"`. In
`src/annealing/sa_eigenvector_two_step.annealing` that expands to a loop over
`["eigenvector", "betweenness", "degree", "clustering"]`, annealing once per
centrality and returning `min(centrality_results, key=lambda x: x[1])`.

Per reported restart, before the fix:

| | anneals | steps | selection |
|---|---|---|---|
| SA | 1 | 30 000 | best-of-1 |
| SGSA | 4 | 120 000 | best-of-4 |

A 4x budget plus a best-of-4 order statistic, on top of the guidance. Fixed by
passing `runs=4` to plain SA in `run_annealing.py` and `scripts/hyperopt_sa.py`.
SGSA is untouched -- it stays exactly as published; only the baseline is levelled.

Checked and clean: both variants end at `mfp = N-2` (SGSA's `None` resolves in
the `SymmetryAproximator` constructor), both runners default to
`--steps 30000 --restarts 5`, and `hyperopt_sa_centrality.py:77` pins the same
`"all"` that production uses, so there is no tune/run mismatch. The
`annealing()` signature defaults (20 000 vs 30 000) are never reached.

### Consequences, done

- `temp` in `hyperparameters/sa_hyperopt_sprime/` was selected under `runs=1`,
  so it no longer described the production configuration. Old directory moved to
  `hyperparameters/superseded/sa_hyperopt_sprime_runs1/`; retuned by umbriel job
  **44764** (qprodu, 32 cores, 500 trials, S'). Result: `temp` 2.844e-05 ->
  **1.747e-05**, best S' 0.14846 -> **0.13875**. Note only 30 of 512 trials ran
  to completion -- the median pruner kills most of them, same as in the earlier
  searches; flag for repro-01 when reporting the tuning protocol.
- The completed SA arm of the production rerun was stale for the same reason.
  Moved to `discarded/sa_runs1/annealing/` on umbriel; resubmitted as job
  **44768**. SGSA (`solutions_v2/annealing_centrality/`) is unaffected.
- `hyperparameters/sa_hyperopt_sprime_wide/` (the temperature-boundary check)
  was also run at `runs=1`. It was diagnostic only -- if the retuned `temp`
  again lands near a bound, redo the wide check at `runs=4`.

## Point 5 -- the across-restart selection used S, not S': FIXED (`d113bcb`)

Found while checking whether GA touches S' anywhere. It does not, and neither
does any other runner's outer loop. Every `run_*.py` scores a restart with
`||A - PAP^T||_F^2 / (n(n-1))` -- that is S -- and picks its best restart with
`np.argmin` over those values. `analyse.Rmd` then rescaled `Min_Value` with
`Min_Fixed_Points`, so the reported `Score_min` was **S' of the S-best restart**,
not `min S'`, and likewise for the median and the max.

The two metrics disagree exactly when restarts differ in fixed points, since
`S' = S n(n-1) / (n(n-1) - F(F-1))` inflates a high-F restart. Measured on the
SA and SGSA arms (2184 graph-method rows): the S-best restart is not the S'-best
on **3.5 %** of rows, overstating the score by 1.09 % on average where it
differs, and **7.1 %** of the medians move. Always in the same direction.

No rerun needed -- `Permutations/{method}_permutations_{stem}_sim{i}.csv` stores
`Value` and `Fixed_Points` for every restart. `scripts/collect_results.py` now
recomputes `SPrime_{min,median,max}` and their matching fixed-point counts from
those files; `analyse.Rmd` reads them and keeps the old rescale only as a
fallback. `--solutions-dir` / `--output` added so `solutions/` and
`solutions_v2/` aggregate separately.

Where S' *is* used correctly: inside `annealing()`, whose best-of-`runs`
selection is `4*SA.energy()/(N(N-1) - fps(fps-1))`. Only the runners' outer loop
over restarts was wrong.

Left alone deliberately: the runners' own `argmin`. It now only decides which
permutation is stored in `{name}.p`, not any reported number, so changing it
mid-study would desynchronise the finished arms for no gain.

## Point 4 -- remaining pairs: NOT YET AUDITED

Same audit still owed for:

- PSO vs PSO-centrality. Note `run_pso_centrality.py` loads
  `sa_centrality_hyperopt` -- wrong parameter directory, check before PSO is
  used for anything.
- ACO vs ACO-centrality.
- QSA and BASIN have no guided/unguided pair, so nothing to isolate; they still
  need the S' production rerun (compute-01).

## Manuscript

Both the SA budget match and the GA restart equalisation are changes to what the
paper describes and must be stated in `\new{}`: the reruns are on levelled
budgets, and the reason is that the guided/unguided contrast should isolate the
guidance. Feed into text-12 (tuning fairness) and the response letter.
