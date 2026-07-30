# Archive

Frozen snapshots. The tarballs themselves are **gitignored** (see `.gitignore`) —
this README is tracked so the archive is documented even when the files are absent.

## `v1-submission_ASOC-D-26-03956_2026-07-29.tar.zst`

The V1 state as submitted to Applied Soft Computing.

| | |
|---|---|
| Manuscript | ASOC-D-26-03956 |
| Title | Similarity-Guided Optimisation Strategies for Approximate Network Symmetry Detection |
| Outcome | Major revision, 4 reviewers |
| Created | 2026-07-29 |
| Size | 8.5 MB compressed, 363 MB uncompressed, 8361 entries |
| Git equivalent | tag `v1-submission` (does **not** include the Overleaf repo, which is gitignored) |

Contents: `data/`, `solutions/`, `results/`, `figures/`, `hyperparameters/`, `src/`,
`scripts/`, `examples/`, all `run_*.py`, `analyse.{Rmd,py,html}`, `README.md`,
`CLAUDE.md`, `requirements.txt`, and the full Overleaf tree
`67851be11a3b6b283ba98815/` (V1 tex + `REVISION/` incl. the reviewer PDF).

Excluded: `venv/`, `mlruns/`, `mlflow.db`, `__pycache__/`, `.git/`, `.neuroflow/`.

**Naming note.** This snapshot predates the GRASS → BASIN rename, so it uses the old
`grass` naming throughout (`src/grass/`, `solutions/grass/`, `run_grass.py`, and
`optimization_method == "grass"` in `results/combined_results.csv`).

Restore with:

```bash
tar -xaf archive/v1-submission_ASOC-D-26-03956_2026-07-29.tar.zst -C <target-dir>
```

Or, for tracked files only:

```bash
git worktree add ../v1-check v1-submission
```

## `v1_published_basin/` and `v1_stale_tree/`

Recovered from `dklepl@umbriel:~/finding_symmetries`, a working tree outside git
that predates `~/projects/finding-graph-symmetries` (last modified February 2026,
contains `run_grass.py`, i.e. BASIN under its old name). Found while cleaning up
stale trees on the cluster; kept because it turned out to be load-bearing.

**Why.** `results/combined_results.csv` — the aggregate the submitted manuscript
reports — is **not** reproducible from `solutions/basin/` in this repository. It
is reproducible from the stale tree. Fraction of published rows that the
committed per-run solution files reproduce, per method:

| method | fraction reproduced |
|---|---|
| annealing | 1.000 |
| annealing_centrality | 1.000 |
| GA | 1.000 |
| ga_cg (SGGA) | 1.000 |
| qsa | 1.000 |
| random | 1.000 |
| **basin** | **0.529** |

For BA n=100 density 40 graph 0 the published CSV reads `Min_Value = 0.270303`,
`Total_Time = 9.251902`; the stale tree matches both, while the repository's
`solutions/basin/` reads `0.273131` / `9.471627` — a later re-run never
propagated into the aggregate. So ~47 % of the published BASIN numbers existed in
exactly one place: an untracked directory on a shared machine. This is the
concrete form of `known_issue_v1_provenance` in
`.neuroflow/project_config.md`, and it is BASIN-specific.

Contents:

- **`v1_published_basin/`** — `solutions/grass/` from that tree: the per-run
  permutations and timings the published BASIN column was computed from. All 28
  timing files reproduce `results/combined_results.csv` at correlation 1.0000 on
  both `Min_Value` and `Total_Time`.
- **`v1_stale_tree/`** — the remaining unique material: `grass_hyperopt/` (the
  tuned BASIN configuration as it stood there), `results/` (its own aggregate),
  and `mlruns/` (its MLflow store, untracked here because `.gitignore` excludes
  `mlruns/`).

Everything else in that tree was either a duplicate of git history or a 7.1 GB
`venv/`, and was not kept.

Not an input to the V2 revision — the V2 reruns (`solutions_v2/`) come from the
current code on levelled budgets and aggregate into
`results/combined_results_v2.csv`. This exists so the V1 numbers in the
submitted manuscript stay checkable.
