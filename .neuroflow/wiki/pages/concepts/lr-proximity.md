---
type: concept
key: lr-proximity
title: Graded proximity to the hemispheric map, and where non-homotopic solutions go
tags: [real-data, sc, hemispheric, metric]
---

## The gap this fills

`homologue_rate` is binary. It scores "sent to the homologue's next-door neighbour"
identically to "swapped with the region beside it in its own hemisphere", and on SC the
solutions are non-homotopic almost everywhere outside the middle of the density ladder.
So the statistic that carries the hemispheric claim discards the answer to the question
the claim provokes: **if beating π_LR means abandoning it, where does the mapping go?**

## The index

    prox(i) = 1 - D[σ(i), π_LR(i)] / mean_j D[j, π_LR(i)]

Distance **from the homologue**, not from `i`. The homologue scores 1; an image as far
from the homologue as an average region scores 0; an ipsilateral local swap scores
negative. Chance-corrected per target, because a centrally-located homologue has a
smaller mean distance to it and a global normaliser would flatter peripheral regions.

`scripts/lr_proximity.py`, tests in `tests/test_aal90_atlas.py`.

## Two reference frames, and why the primary one is spatial

| frame | `--distance` | source |
|---|---|---|
| **MNI centroid distance (primary)** | `spatial` | `src/data/aal90_atlas.csv` |
| consensus hop distance (sensitivity) | `hops` | shortest paths on edges ≥50% of subjects share |

Hop distance is **derived from the same edges whose symmetry is the result**, so a graded
index built on it can be inflated by the structure it is meant to characterise. MNI
centroids cannot be: they are a property of the atlas. The two agree to ≤0.12 everywhere
and ≤0.05 in most cells, which is the useful outcome — they can fail differently and do
not.

Beside the metric runs a categorical axis distance cannot express: does the image land in
the homologue's **Yeo-7 network**. L-DMN → R-DMN is a better near-miss than L-DMN →
R-Visual even when the two are equidistant in millimetres. Chance is **0.146**, not 1/8 —
the categories are unequal (Default 18, Visual 14, Subcortical 14, …) and a random image
hits at `Σ p_c²`.

## The measured answer (plain TS, fp=0 arm, best restart, 88 subjects)

`results/real_sc_v2_fp0_proximity_{spatial,hops}.csv`, 2026-08-08. `proxNH` and `netNH`
are restricted to the regions that are **not** sent to the homologue — the ones
`homologue_rate` throws away.

| density | win/tie/lose | homologue | prox | proxNH | netNH (chance 0.15) |
|---|---|---|---|---|---|
| 5% | 16/6/66 | 0.17 | 0.35 | 0.18 | 0.19 |
| 10% | 40/37/11 | 0.89 | 0.97 | 0.65 | 0.50 |
| 15% | 66/16/6 | 0.84 | 0.95 | 0.66 | 0.43 |
| 40% | 85/1/2 | 0.56 | 0.78 | 0.50 | 0.33 |
| OMSTk2 | 21/6/61 | 0.02 | 0.10 | 0.04 | 0.15 |
| OMSTk4 | 28/26/34 | 0.87 | 0.95 | 0.55 | 0.38 |
| OMSTk7 | 60/13/15 | 0.81 | 0.94 | 0.64 | 0.33 |
| OMSTk15 | 82/0/6 | 0.60 | 0.81 | 0.54 | 0.33 |

**The label for the 40% cell.** `homologue_rate = 0.56` reads as "half the map is wrong".
It is not: the other half lands 0.50 of the way from chance to the homologue and hits the
homologue's own network at 0.33, more than twice chance. The solution is a **perturbed
mirror** — contralateral throughout, homologous-or-adjacent for most of the rest. Beating
π_LR at 40% is refining it, not abandoning it.

**The two regimes where it genuinely abandons it** are 5% and OMSTk2, and they are the
same two cells where TS mostly *loses* to π_LR. There `prox` is 0.35 / 0.10 and the
network rate is 0.19 / 0.15, i.e. **at chance** — the search is not finding a different
interpretable symmetry, it is failing to find one. That is the honest reading, and it is
what stops "TS beats π_LR at 5% on 16 subjects" from being oversold: those winners are
not landing anywhere structured.

SGTS-A (`tabu_hybrid`) is uniformly at or below plain TS on every column here, consistent
with [[real-sc-ts-recovers-hemispheric-map]].

## What the atlas table buys beyond this

`scripts/build_aal90_atlas.py` derives the centroids and networks once from nilearn's AAL
SPM12 and Yeo-2011, and asserts on rebuild that the atlas's own 90 cerebral labels equal
`AAL90_LABELS` in order and that homologous centroids are mirror images (max error 8.2 mm,
mean 3.8 mm). That last check **verifies the interleaved ordering from anatomy**, which
matters because `aal90_labels.py` previously justified it from the connectivity data
itself — circular, if the question is whether the ordering is right. `pi_LR` is also the
nearest-mirror assignment for 88 of 90 regions, pinned in the tests.
