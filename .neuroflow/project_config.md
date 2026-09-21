# Project config

project_name: Finding Graph Symmetries
institution: Institute of Computer Science, Czech Academy of Sciences
researcher: Dominik Klepl
active_phase: paper
paper_stage: revision (V2)
plugin_version: 0.2.18
auto_issue_reporting: yes
default_mode: critic

## Manuscript

target_journal: Applied Soft Computing
manuscript_id: ASOC-D-26-03956
title: Similarity-Guided Optimisation Strategies for Approximate Network Symmetry Detection
v1_submitted: 2026-03-18 (git tag `v1-submission`)
v1_decision: major revision, 4 reviewers (R1 04/07/2026, R2 17/06/2026, R3 21/07/2026, R4 22/07/2026)
draft_format: LaTeX, Overleaf repo `67851be11a3b6b283ba98815/` (gitignored, separate git remote)
revision_workspace: >
  `67851be11a3b6b283ba98815/` root — `approx_sym_ga_ann.tex` is the live V2 manuscript.
  David Hartman originally set the revision up in a `REVISION/` subfolder, but Overleaf
  compiles from the project root and refused to build a main document inside a subfolder,
  so on 2026-07-29 the revision was promoted to the root and the submitted version moved
  to `V1/` (do not edit). Also at the root: `reply_ASOC-D-26-03956.tex` (reply to
  reviewers, in progress) and `review/ASOC-D-26-03956-reviews.pdf`.

revision_markup: >
  Every change made for V2 must be wrapped in `\new{...}`, defined in the preamble of
  `approx_sym_ga_ann.tex` as `\textcolor{blue}{#1}`. Redefining it to the identity
  produces a clean copy for the final version.

manuscript_variants: >
  `approx_sym_ga_ann.tex` (sn-mathphys-ay) is the **only** file edited during
  the revision. `approx_sym_ga_ann_numlit.tex` (sn-mathphys-num) differs from
  it solely in the `\documentclass` line, so it is deliberately left at the V1 body and
  will have the body copied over once the revision is final. Do not edit it in the
  meantime.
  Note: the manuscript cannot be compiled locally (`algorithm.sty` is missing from the
  system TeX install); compilation is checked on Overleaf.

## Research

research_question: >
  Does node-similarity guidance improve permutation-space optimisation for approximate
  network symmetry detection — and does BASIN, a bilinear continuous relaxation, beat
  the existing QSA/SA reference methods? Symmetry score
  S(A, P) = ||A - PAP^T||_F^2 / n(n-1); S'(A, P) is the fixed-point-normalised variant
  and is the primary reported metric.

research_area: Graph theory / metaheuristic optimisation (approximate graph symmetries)
modality: none — synthetic graphs (Barabasi-Albert, Erdos-Renyi, Lateral Random Model),
  sizes 20/50/100, densities 15%/40%, LRM rewiring levels 0-3
writing_style: Accessible but rigorous; balances technical depth with readability.
  British English spelling and idioms throughout.

tools:
  - Python: NumPy, NetworkX, SciPy, Optuna, MLflow, PyTorch, PyTorch Geometric, Click, Pandas
  - R: ggplot2, dplyr, rstatix (statistical evaluation, figures via analyse.Rmd)

## Methods

Contributions: **SGGA** (similarity-guided GA) and **BASIN** (Bilinear Approximate
Symmetry INference). Guidance also added to SA (guided SA / SGSA).

naming: GRASS was renamed to **BASIN** on 2026-07-29 (commit `c0cbb12`). The manuscript
  always used BASIN; only the repository lagged. Anything at or before tag
  `v1-submission` uses the old `grass` naming.

| Method | Key | Results in V1 |
|---|---|---|
| Simulated annealing | `annealing` | yes |
| SA + centrality guidance (SGSA) | `annealing_centrality` | yes |
| Genetic algorithm | `GA` | yes |
| GA + centrality guidance (SGGA) | `ga_cg` | yes |
| QSA (Frank-Wolfe baseline) | `qsa` | yes |
| BASIN | `basin` | yes |
| Random search | `random` | yes |
| PSO | `pso`, `pso_centrality` | **implemented, never run** |
| ACO | `aco`, `aco_centrality` | **implemented, never run** |

PSO and ACO are fully implemented with runners and tuned hyperparameters but absent
from `results/combined_results.csv`. Running them is the cheapest answer to R2.5/R4.2
("add more metaheuristic baselines").

## V2 status

- V1 frozen: git tag `v1-submission`, branch `main`, tarball `archive/` (see archive/README.md)
- Working branch: `v2-revision`
- Reviewer comments broken into task cards in `.neuroflow/tasks/inbox/`
- Task board was never moved past `inbox`; git and `docs/revision_dossier.md` are the
  record of what was done. Do not read the empty `done/` as "nothing finished".
- V2 compute is **complete** (as of 2026-09-14): four graph families with the MMM,
  17 arms of which 14 are tuned, the real SC and HCP FC corpora, three benchmark
  networks, the BASIN component ablation, planted recovery and scalability. Results
  are in `results/`, the LaTeX fragments in `tables/`, the 82 numbered figures in
  `figures/`, and the evidence base in `docs/revision_dossier.md`.
- Remaining: the prose. `reply_ASOC-D-26-03956.tex` still has 40 `\hl{TBA}` blocks and
  the manuscript's Methods, Data, Results, Discussion and Conclusion are still V1.
- Known gaps: `tables/guidance_status.tex` is stale (2026-08-12, no SGGA/SGBASIN rows);
  PSO, SGPSO, SGDE and SGBASIN were never run on the benchmark networks.

known_issue_v1_provenance: >
  The submitted `results/combined_results.csv` (commit 0bb4daf, 2026-03-18) cannot be
  regenerated from the committed `solutions/`. `solutions/basin/` last changed at
  41039b5 (2026-01-23) and reproduces the *January* BASIN rows exactly (1092/1092),
  whereas the submitted CSV matches only 433/1092. So 659 submitted BASIN rows came
  from a re-run whose per-run solution files were never committed. Impact on
  conclusions is small (15 of 28 conditions identical, median |delta S| = 0, max
  0.0145 on LRM n=100 d=15 rew=2, direction mixed: 7 worse / 6 better), but the
  provenance gap is exactly what R2 comment 6 asks about. Resolution: BASIN is being
  re-run for V2 anyway (retuning against S'), so regenerate cleanly and commit the
  solution files with the CSV.

## Output paths

| Phase | Path |
|---|---|
| data-analyze (code) | scripts/, src/ |
| data-analyze (outputs) | results/ |
| data-analyze (figures) | figures/ |
| paper (V2) | 67851be11a3b6b283ba98815/ |
| archive | archive/ |

recommended_phases: [data-analyze, paper, review, output]

flowie_profiles:
  - handle: klepl
    repo: klepl/flowie

hive_repo: cobragroup/cobrain

collaborators:
  - name: David Hartman
    handle: david.hartman.cz
