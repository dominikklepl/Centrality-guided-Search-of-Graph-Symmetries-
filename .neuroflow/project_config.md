# Project config

project_name: Finding Graph Symmetries
institution: Institute of Computer Science, Czech Academy of Sciences
researcher: Dominik Klepl
active_phase: paper
plugin_version: 0.2.18
auto_issue_reporting: yes
default_mode: critic
target_journal: Applied Soft Computing

research_question: >
  Do centrality-guided variants of metaheuristic optimisers find better approximate
  graph automorphisms (lower symmetry score S(A) = ||A - PAP^T||_F^2 / n(n-1)) than
  their unguided counterparts, across graph families and sizes?

research_area: Graph theory / metaheuristic optimisation (approximate graph symmetries)
modality: none — synthetic graphs (Barabasi-Albert, Erdos-Renyi, Lateral Random Model),
  sizes 20/50/100, densities 15%/40%
draft_format: LaTeX (Overleaf repo `67851be11a3b6b283ba98815/`, main.tex)
writing_style: Accessible but rigorous; balances technical depth with readability.
  British English spelling and idioms throughout.

tools:
  - Python: NumPy, NetworkX, SciPy, Optuna, MLflow, PyTorch, PyTorch Geometric, Click, Pandas
  - R: ggplot2, dplyr, rstatix (statistical evaluation, figures via analyse.Rmd)

algorithms: SA, GA, PSO, ACO, QSA, GRASS — each with and without centrality guidance

status: All algorithm runs complete (`solutions/`, `results/combined_results.csv`),
  analysis rendered (`analyse.html`), manuscript drafting underway.

recommended_phases: [paper, review, output]

## Output paths

| Phase | Path |
|---|---|
| data-analyze (code) | scripts/, src/ |
| data-analyze (outputs) | results/ |
| data-analyze (figures) | figures/ |
| paper | 67851be11a3b6b283ba98815/ |

flowie_profiles:
  - handle: klepl
    repo: klepl/flowie

hive_repo: cobragroup/cobrain

collaborators:
  - name: David Hartman
    handle: david.hartman.cz
