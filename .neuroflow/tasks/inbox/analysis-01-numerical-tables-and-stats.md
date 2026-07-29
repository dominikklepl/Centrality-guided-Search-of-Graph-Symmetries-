---
id: analysis-01
title: Numerical tables, effect sizes, and stats out of the appendix
reviewers: [R2.5, R3]
type: analysis
effort: medium
---

R2.5: the figures lean heavily on boxplots and critical-difference diagrams. Add numerical
tables with median and IQR (or mean and SD), plus test statistics and effect sizes for the
main comparisons.

R3: "best method" claims for BA/ER rely on visual boxplot inspection in the main text while
the rank tests sit in the appendix. Promote the Nemenyi results into the main text so the
claims are backed where they are made.

Work in `analyse.Rmd` (rstatix). Effect sizes are missing entirely at present.

## Added 2026-07-29: cost-normalised reporting (decision: cost table only)

The V1 compute budgets are extremely uneven — SGGA 5011 CPU-hours against QSA 24.6 and
BASIN 3.2 (from `solutions/*/*/*_time_*.csv`, 196 files). Nobody has raised it yet, but
repro-01 commits us to publishing wall-clock, so the ~1500x gap becomes visible.

Include in the main results:
- wall-clock and iteration budget per method alongside the S' values
- an efficiency column (best S' per CPU-second, or S' at matched wall-clock from the
  existing per-iteration timings)

Frame it as BASIN's efficiency advantage (near-SGGA quality at ~0.06 % of the cost),
not as an SGGA handicap. A budget-matched *re-run* was explicitly declined (2026-07-29)
as out of scope for V2; do not silently imply the budgets were equal.
