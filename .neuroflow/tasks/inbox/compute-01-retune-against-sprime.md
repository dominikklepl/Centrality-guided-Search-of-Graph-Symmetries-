---
id: compute-01
title: Retune hyperparameters against the primary metric S(prime)
reviewers: [R2.3]
type: experiment
effort: large
blocks: [analysis-01, text-08]
status: approach decided 2026-07-29
---

## DECISION (Dominik, 2026-07-29)

Full Optuna retune against S' for the cheap methods (SA, SGSA, QSA, BASIN, random);
**no** retune for SGGA — a parameter-sensitivity sweep on a subset of graphs plus an
explicit statement of its compute budget instead.

Rationale, from the V1 timing files (`solutions/*/*/*_time_*.csv`, 39 graphs x 28
conditions per method):

| Method | CPU-hours | mean s/graph |
|---|---|---|
| ga_cg (SGGA) | 5011 | 16521 |
| GA | 545 | 1797 |
| qsa | 24.6 | 81 |
| annealing_centrality | 23.3 | 77 |
| random | 15.0 | 49 |
| basin | 3.2 | 10.6 |
| annealing | 1.9 | 6.2 |

At 4.6 h per evaluation graph a 50-trial Optuna search over SGGA is ~250k CPU-hours;
one full SGGA sweep is 162 wall-hours on a single 32-core umbriel node (31 workers),
about 1.7 days split by graph type over four nodes. Retuning the other six methods is
roughly one node-day in total.

Runs on umbriel via OpenPBS: request 32 cores per node, runners use `cpu_count()-1`.

R2.3: SA, QSA and BASIN were tuned on S(A,P) (Sec 4.2.1) but Sec 4.2.2 and the Results
report S(prime)(A,P) as the primary metric. Since S(prime) changes the treatment of fixed
points, the mismatch may reorder the methods.

Options, cheapest first:
1. Parameter-sensitivity analysis showing the ranking is insensitive to the tuning metric.
2. Full retune against S(prime) via `scripts/hyperopt_*.py`.
3. Argue the mismatch is harmless (weakest; the reviewer pre-empts this).

Also: SGGA was excluded from tuning but compared against tuned competitors. At minimum
give it a reduced tuning budget or a sensitivity analysis so the comparison is interpretable.

Note: regenerating BASIN results also fixes the V1 provenance gap recorded in
project_config.md (known_issue_v1_provenance).
