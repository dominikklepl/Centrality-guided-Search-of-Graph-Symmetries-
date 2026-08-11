# Wiki index

Literature and method provenance for the V2 revision (ASOC-D-26-03956). Page types and
frontmatter fields are defined in `schema.md`.

## Sources

| Page | Reference | BibTeX key | PDF |
|---|---|---|---|
| [[taillard1991robust]] | Taillard (1991), Robust taboo search for the QAP | `taillard1991robust` | paywalled, not stored |
| [[glover1989tabu]] | Glover (1989), Tabu Search — Part I | `glover1989tabu` | `literature/glover1989_tabu_search_part1.pdf` |
| [[paul2010]] | Paul (2010), Efficient implementation of robust tabu search for sparse QAP | not cited | `literature/paul2010_efficient_rots_sparse_qap.pdf` |
| [[pidnebesna2025computing]] | Pidnebesna et al. (2025), Computing approximate symmetries of complex networks | `pidnebesna2025computing` | `literature/pidnebesna2023_computing_approximate_symmetries.pdf` (arXiv v1) |

Also in `literature/`: Glover (1990), Tabu Search — Part II, kept for reference but not cited
and without its own page.

## Concepts

| Page | What it defines | Code |
|---|---|---|
| [[lr-proximity]] | graded distance from the contralateral homologue, and the Yeo near-miss axis | `scripts/lr_proximity.py`, `src/data/aal90_atlas.py` |

## Methods

| Page | Keys in results | Code | Status |
|---|---|---|---|
| [[tabu-search]] | `tabu`, `tabu_centrality` | `src/tabu/` | in progress (compute-10) |
