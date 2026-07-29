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

Open question for the budget-matched runs: match **wall-clock** or
**core-seconds**? SGGA runs 10 islands in parallel internally, so its
core-seconds are ~10x its wall time, and the V1 timings above were not
necessarily measured on umbriel. Cleanest is a self-calibrating wall-clock
budget per graph with the achieved restart count recorded alongside.

See also `.neuroflow/reasoning/general.json` entries 9 and 10.
