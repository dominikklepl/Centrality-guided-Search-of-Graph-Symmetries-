---
id: text-12
title: Discuss the unequal tuning of GA
reviewers: [R3]
type: writing
effort: small
---

R3: GA was not hyperparameter-tuned like the other methods, yet is criticised for being
slow — that reads as an unfair comparison. Either tune it (see compute-01) or state the
asymmetry plainly and qualify the speed criticism.

## Decision (2026-07-29)

Do **not** tune. Disclose, measure sensitivity, and remove the compute confound.

Cost, from committed `Total_Time` (wall seconds per graph, SGGA at 10 restarts,
all other methods at 5):

| method | n=20 | n=50 | n=100 | total wall |
|---|---|---|---|---|
| annealing | 2.8 | 4.9 | 8.7 | 1.8 h |
| basin | 8.8 | 9.9 | 10.8 | 3.2 h |
| qsa | 1.6 | 8.6 | 179.7 | 24.6 h |
| annealing_centrality (SGSA) | 35.4 | 61.7 | 105.8 | 23.3 h |
| GA | 930 | 958 | 2926 | 545 h |
| **ga_cg (SGGA)** | **4070** | **8081** | **29111** | **5011 h** |

One Optuna trial over the training set costs SGGA ~230 wall-hours, so the
500-trial budget the other four methods received is ~13 years. Not affordable,
and the reviewer's own point cuts our way: an untuned method is handicapped, so
disclosing it costs us nothing. The genuine exposure is the ~1000x compute gap.

Three things to write:

1. **State the asymmetry.** SA, SGSA, QSA and BASIN each got 500 Optuna trials
   against the training set; GA and SGGA use the authors' defaults (N=90,
   k=10, PCX=0.1, PMUT=0.15, steps=100). Say why (the number above).
2. **Cite the sensitivity grid** (`scripts/sensitivity_ga.py`, results in
   `runs/sensitivity/`): N, k, PCX and PMUT each varied one at a time on
   training graphs at n=20 and n=50. Report the spread and compare it to the
   between-method gaps. Note that guidance strength is not a parameter --
   `Mutation.mutate` sums degree and betweenness centrality with no
   coefficient, so GA-vs-SGGA *is* the guidance ablation.
3. **Qualify the speed criticism with the budget-matched runs**, not with
   prose. Give SA/SGSA/QSA/BASIN SGGA's per-graph compute and report what they
   reach. If they still lose, the speed claim stands on measurement; if they
   catch up, that is the honest result and belongs in the paper.

**Resolved (2026-07-29): self-calibrating wall-clock budget per graph, with the
achieved restart count recorded.**

    budget(graph) = calibration x core_factor x SGGA's V1 Total_Time(graph)

* `calibration` removes the unrecorded hardware difference. `scripts/calibration_factor.py`
  re-runs SA over the whole test set at the published configuration into
  `solutions_calib/` and takes the median `Total_Time` ratio against V1. SA is
  used because it costs 1.8 h and shares the code path and timing definition.
* `core_factor = 1` matches SGGA's **wall** time. Every method here runs
  single-threaded, while SGGA's wall time came from a ~10-island parallel run,
  so the baselines receive roughly a tenth of SGGA's core-seconds. State this:
  it makes the comparison conservative in SGGA's favour, which is the safe
  direction. `core_factor = 10` matches core-seconds and is affordable only for
  the smaller graphs.
* The **achieved restart count** is written next to every score, so a reader can
  check how much computation was actually spent rather than trust the budget.

Scope: one graph per test file (28 graphs x 4 methods = 112 cells), ~528
core-hours, ~17 h on one 32-core chunk. `scripts/budget_matched.py`, results in
`runs/budget/`, nothing written to `solutions/`.

See also `.neuroflow/reasoning/general.json` entries 9 and 10.

## Update (2026-07-29): sensitivity grid moved to the test set at n=100

The first pass (`runs/sensitivity/`, 432 rows, training graphs, n=20 and 50)
does **not** answer R3. Paired against the baseline configuration:

| param | value | delta S' | t |
|---|---|---|---|
| N | 30 / 60 / 150 | +0.0043 / +0.0009 / +0.0002 | 2.96 / 0.42 / 0.15 |
| PCX | 0.05 / 0.3 / 0.6 | +0.0025 / +0.0023 / +0.0022 | ~1.6 |
| PMUT | 0.05 / 0.3 / 0.5 | +0.0018 / +0.0020 / +0.0027 | 1.7-2.6 |
| k | 5 / 20 | +0.0014 / -0.0003 | 1.17 / -0.32 |

Nothing beats the published setting by more than 0.0003, worst degradation
0.0043. But on the same size range the published GA-to-SGGA gap is only
**+0.0031** (55.1% wins) -- smaller than the largest tuning effect. The
argument "tuning cannot explain the advantage" therefore fails on n=20/50 and
has to be made at n=100, where the gap is +0.0219.

Rerun submitted 2026-07-29 as jobs 44717-44724: `data/test/`, sizes 20/50/100,
336 cells over 28 graphs, 8 shards, output `runs/sensitivity_test/`. Running
on the evaluation graphs is defensible because no parameter is ever selected
from the grid -- the published configuration stays published and the grid is a
robustness report, so the spread is directly comparable to the between-method
gaps in the results tables. Rationale is in the script docstring.

Cite `runs/sensitivity_test/` in point 2 above, not `runs/sensitivity/`.
