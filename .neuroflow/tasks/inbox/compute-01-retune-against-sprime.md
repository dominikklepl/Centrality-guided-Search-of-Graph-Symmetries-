---
id: compute-01
title: Retune hyperparameters against the primary metric S(prime)
reviewers: [R2.3]
type: experiment
effort: large
blocks: [analysis-01, text-08]
---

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
