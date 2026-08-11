# Wiki log

One line per write.

- 2026-07-31 — `schema.md` created: page types `sources/` and `methods/` with their frontmatter.
- 2026-07-31 — `pages/sources/taillard1991robust.md` created (compute-10); records that the reference implementation `tabou_qap.cpp` could not be retrieved.
- 2026-07-31 — `pages/sources/glover1989tabu.md` created (compute-10).
- 2026-07-31 — `pages/sources/paul2010.md` created (compute-10); carries the delta formulas and the three move-selection rules the implementation follows.
- 2026-07-31 — `pages/methods/tabu-search.md` created (compute-10): TS and SGTS, four departures from stock Ro-TS.
- 2026-07-31 — `index.md` created.
- 2026-08-08 — `pages/sources/pidnebesna2025computing.md` created (A0): the prior work by four of our co-authors on the same 88-subject SC set. Carries the delta table, the score mismatch (their eq. 1 is the unsquared Frobenius norm, and disagrees with their own "number of distinct pairs" justification by a square root), the block-vs-interleaved ordering, and the instruction to re-check everything against the published ISF version before it enters the manuscript. Preprint PDF added to `literature/`.
- 2026-08-08 — `pages/concepts/lr-proximity.md` created (A0 follow-on): the graded index answering "if beating pi_LR means abandoning it, where does the mapping go". Carries both reference frames (MNI centroids primary, consensus hops as sensitivity, agreeing to <=0.12), the Yeo-7 near-miss axis with its 0.146 chance rate, and the measured table. Result: at 10-40% the non-homotopic images are near-misses (proxNH 0.50-0.66, network rate 2-3x chance), so 40%'s homologue_rate of 0.56 is a perturbed mirror rather than half a wrong map; at 5% and OMSTk2 the network rate is at chance, i.e. the search is failing rather than finding a different symmetry.
- 2026-08-08 — `pages/sources/pidnebesna2025computing.md` revised: exact S' ties against pi_LR are a third category (6/37/16/1 at 5/10/15/40%), and tied restarts differ by 0.47 vs 0.01 in homologue rate, so the best-restart tie rule is load-bearing.
