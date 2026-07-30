---
id: repro-01
title: Reproducibility package — code, seeds, versions, hyperparameter table
reviewers: [R2.6]
type: infrastructure
effort: small
---

R2.6: no code, random seeds, software versions, hardware details, or complete tuned
hyperparameter list. Sec 5.3 promises a tuned-configuration table in the Appendix that the
reviewer could not find.

Done:
- input graphs now tracked in git (commit 4c164fe); generator uses `base_seed = 42`
- **`run_random.py` recovered** (commit 3844927). The random baseline is reported in the
  paper but no script for it existed in the tree: `41039b5` ("final results", 2026-01-23)
  deleted it while adding the final figures. Recovered from `41039b5~1` and verified —
  with its defaults (`--n-iter 10000 --restarts 5`) it reproduces
  `solutions/random/BA/random_time_BA_nNodes20_density15.csv` **bit-exactly across all 39
  graphs**, every value and every fixed-point count. So the random baseline is fully
  reproducible and this hole is closed. Contrast with SGGA below, which is not.

To do:
- **Pin `requirements.txt`** — every dependency is currently `>=`, so the environment is
  not reproducible. Freeze the venv (`pip freeze`) into a lockfile and report versions.
- Publish the code (Zenodo DOI or public GitHub) and cite it in the manuscript.
- Report hardware (CPU model, core count, GPU if BASIN used one) and per-method wall-clock.
- Emit the actual tuned-hyperparameter table into the Appendix from
  `hyperparameters/*/best_params.pkl` rather than describing it in prose.
- Record per-run seeds. Check whether the optimisers seed deterministically; BASIN takes a
  `seed` argument but check what the runners pass.
- Fix the V1 provenance gap (see project_config.md known_issue_v1_provenance): commit the
  solution files together with the aggregated CSV so `scripts/collect_results.py` always
  reproduces `results/combined_results.csv`. Consider a CI check or a make target.

## Concrete evidence the `>=` pins are already broken (2026-07-29)

`requirements.txt` says `numpy>=1.24.0`. Under NumPy 2.4.6 (the cluster venv) GA and
SGGA crashed on the first mutation:

```
ValueError: setting an array element with a sequence.
  src/genetic_algorithm/individual.py:214 in mutate
```

`Mutation.mutate` drew its first swap position with `rng.choice(n, size=1, p=xxx)`, a
length-1 array, then assigned it into a scalar slot. NumPy deprecated that in 1.24 and
made it an error in 1.25 — so **the published GA/SGGA results can only have been produced
on NumPy < 1.25**, which `requirements.txt` permits but does not record. Fixed in
`individual.py` by taking element `[0]` (same draw, same RNG stream).

This makes the pinning item non-optional: state the NumPy version used for V1, and pin an
upper bound or ship a lockfile.

## The V1 provenance gap is BASIN-specific and was nearly lost (2026-07-30)

`known_issue_v1_provenance` now has a concrete form. Measured the fraction of rows in the
published `results/combined_results.csv` that the committed per-run solution files
reproduce, per method:

| method | fraction reproduced |
|---|---|
| annealing | 1.000 |
| annealing_centrality | 1.000 |
| GA | 1.000 |
| ga_cg (SGGA) | 1.000 |
| qsa | 1.000 |
| random | 1.000 |
| **basin** | **0.529** |

So six of seven methods are fine and the gap is entirely BASIN. For BA n=100 density 40
graph 0 the published CSV reads `Min_Value = 0.270303`, `Total_Time = 9.251902`; the
repository's `solutions/basin/` reads `0.273131` / `9.471627`, i.e. a later re-run that was
never propagated into the aggregate.

The matching numbers were found in `dklepl@umbriel:~/finding_symmetries`, an untracked
working tree outside git (last modified February 2026, still `run_grass.py`), while cleaning
up stale directories on the cluster. **~47 % of the published BASIN numbers existed in
exactly one place, on a shared machine, outside version control.** Preserved in commit
`7a0cb9a` as `archive/v1_published_basin/` (28/28 timing files reproduce the published CSV
at correlation 1.0000 on both columns) and `archive/v1_stale_tree/` (`grass_hyperopt/`, that
tree's own `results/`, its `mlruns/`).

For the response letter: this is the strongest argument for the CI/make-target check already
listed above -- the aggregate must be derivable from committed per-run files, checked
automatically, because a manual re-run silently desynchronised one method's column and
nothing caught it for six months.
