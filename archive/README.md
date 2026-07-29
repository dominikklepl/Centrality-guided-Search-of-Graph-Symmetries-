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
