---
type: source
key: pidnebesna2025computing
title: Computing approximate symmetries of complex networks
authors: [Pidnebesna, A., Hartman, D., Pokorná, A., Straka, M., Hlinka, J.]
year: 2025
venue: Information Systems Frontiers (arXiv preprint 2312.08042, 2023)
doi: 10.1007/s10796-025-10585-3
local_pdf: "literature/pidnebesna2023_computing_approximate_symmetries.pdf"
tags: [qsa, approximate-symmetry, prior-work, brain, co-authors]
---

## Status of this page

Everything below is read off the **arXiv v1 preprint** (2312.08042v1, 13 Dec 2023), which
is the copy in `literature/`. The published Information Systems Frontiers version carries a
different title (*Computing Approximate Global Symmetry of Complex Networks with
Application to Brain Lateral Symmetry*) and may differ in the numbers. **Nothing here goes
into the manuscript until it is re-checked against the published version** — this page is
the working record, not the citation.

## Why this page exists

Four of this paper's authors wrote it, it is the source of the QSA method we reimplement,
and — the part the manuscript does not currently say anywhere — **it uses our SC dataset**.
A reader who knows this paper will otherwise read the V2 real-data section as a re-report of
its brain experiment. The delta has to be stated explicitly.

## What it says

Relaxes the discrete search to the Birkhoff polytope, `min_{P ∈ D_n} −tr(A P A^T P^T −
diag(c) P)`, solved by a Frank-Wolfe first-order method after Vogelstein et al. (2015) and
projected back with a linear assignment problem. That method is QSA. The fixed-point
question is handled by the `diag(c)` penalty rather than by a constraint. The comparison
method is **AFP** — Liu's simulated annealing modified to allow up to `K` fixed points,
here run with **`K = n/2`**.

## The delta against V2

| | this paper | V2 |
|---|---|---|
| methods | AFP, QSA | up to 13, incl. TS / SGTS / SGTS-A |
| graph sets | SC binarised at **5% density only** | 4 proportional densities + 4 OMST |
| runs | 30 per subject, best kept | restarts per method, per the synthetic protocol |
| score | `S(A) = ‖A − PAP^T‖_F / (n(n−1))` | `S' = ‖A − PAP^T‖₁ / (n(n−1) − F(F−1))` |
| fixed points | AFP up to `K = n/2`; QSA penalises via `diag(c)` | two declared arms, `F ≤ 0.25n` and `F = 0` |
| node order | **block**: "the first 45 regions correspond to the left hemisphere" | **interleaved**, `hemisphere(i) = i % 2` |
| brain finding | from random init, *neither* method beats the LR permutation; initialised at LR, AFP beats QSA | TS rediscovers π_LR at mid density and beats it at 40% |

### The score is not the same quantity, and their own two statements disagree

Their eq. (1) is printed as the **unsquared** Frobenius norm over `n(n−1)`, with no
fixed-point correction. But the preceding definition, `ε(A,P) = ¼‖A − PAP^T‖_F`, is
justified in the text by "the constant 1/4 is chosen so that the resulting norm gives the
number of distinct pairs" — and on a 0/1 difference matrix that holds for the **squared**
norm (equivalently `‖·‖₁`), not for `‖·‖_F`. So the printed formula and the stated intent
differ by a square root, and which one the reported numbers are on cannot be settled from
the text alone.

Our manuscript's `‖·‖₁` (eq. `s_value` / `s_fp_value` in `approx_sym_ga_ann.tex`) is the
version consistent with their *intent*: for a binary matrix `‖·‖₁ = ‖·‖_F² = D`, the pair
count. Either way the two papers' printed numbers are not directly comparable, because of
the fixed-point denominator if nothing else. Say so rather than inviting the comparison.

### Ordering, and why it is a repo test

They state the block convention outright; our pickles are interleaved. Measured on
`SC_nNodes90_density5.p`, mean `S'(π_LR)` is **0.0259 interleaved vs 0.0839 block against
0.0950 for a random derangement** — i.e. the block map is indistinguishable from random on
our files. `tests/test_aal90_ordering.py` pins this, because a convention flip silently
invalidates every alignment number in the paper while leaving the pipeline green.

### How to frame it

As an extension, and at 5% as a **modest improvement on their negative result — not a
replication of it**. Their Figure 7A settles the strength of their claim: the violins of
`S(A) − S(LR)` for both AFP and QSA lie **entirely above zero**, roughly +0.005 to +0.030,
so their win rate against π_LR from random initialisation is **0 of 88**. Ours at the same
density is 16 of 88.

**The win rates are directly comparable even though the scores are not.** In the `F = 0`
arm our denominator is `n(n−1)`, exactly theirs, and `√·` is monotone — so the *sign* of
`S − S(LR)` is invariant to which of the two scores is used. Only the magnitudes differ.
This is why the fp=0 arm is the only one that may be set beside their figure.

Measured 2026-08-08 on `results/real_sc_v2_fp0_runs.csv`, plain TS, best of **5**
restarts per subject (against their best of 30), 88 subjects. **Exact ties are a third
category and a large one**, so the win/lose dichotomy their figure implies is not the right
partition of ours:

| density | win | tie | lose | median homologue rate |
|---|---|---|---|---|
| 5% | **16** | 6 | 66 | 0.17 |
| 10% | 40 | **37** | 11 | 0.89 |
| 15% | 66 | 16 | 6 | 0.84 |
| 40% | 85 | 1 | 2 | 0.56 |
| OMSTk2 | 21 | 6 | 61 | 0.02 |
| OMSTk4 | 28 | 26 | 34 | 0.87 |
| OMSTk7 | 60 | 13 | 15 | 0.81 |
| OMSTk15 | 82 | 0 | 6 | 0.60 |

A tie is `|S' − S'(π_LR)| < 1e-12`, and at 10–15% it is TS *finding* π_LR — median homologue
rate 0.96 / 0.98 in the tie cells. So the fraction of subjects on which TS is **not worse**
than π_LR is 0.25 / 0.88 / 0.93 / 0.98, and the ladder story is stronger than the strict-win
column alone says. At 5% the six ties are the opposite case: homologue rate 0.11, i.e. a
*different* permutation that happens to score identically.

**Tie-breaking is a live reporting hazard, not a technicality.** Distinct restarts reach
byte-identical S' with wildly different alignment — subject 4 at 5% has restarts 0 and 2
both at S' = 0.0294632, with homologue rate 0.467 and 0.011. Any statistic conditioned on
"the best restart" therefore depends on the tie rule. `hemispheric_alignment.py` uses strict
`<` over restarts in file order, so it keeps the first best; a `sort_values().groupby().first()`
re-derivation does not reproduce it (pandas' default sort is not stable) and shifts the median
homologue rate. Reproduce the scorer's rule or read its CSV — never re-derive with a sort.

Two separate claims come out of this, and they should be made separately:

1. **At 5%, TS beats π_LR where AFP and QSA never do** — 16/88 against 0/88, from a sixth
   of the restart budget and under a stricter fixed-point rule than their `K = n/2`. The
   margins are small (median `S(LR) − S = 0.0015`, max 0.0065) and 75% of subjects still lose
   to π_LR, so the honest reading is that their conclusion is *nearly* right at this density
   and a better search chips at it rather than overturning it. SGTS-A is weaker here, 9/88.
2. **The density ladder is where it actually reverses**, 16/88 → 85/88 strict wins (0.25 →
   0.98 not-worse), which their single rung could not see. This is the claim the section
   should be built on.

A caveat that must travel with claim 1: the 5% winners have a **lower** homologue rate than
the losers (0.044 vs 0.256). Where TS beats π_LR at 5% it is walking away from the
hemispheric map, not refining it — which is the opposite of what happens at 10–15%, where
the homologue rate peaks at 0.84–0.89. Beating π_LR and recovering π_LR are different
events, and only the middle of the ladder does both.

**Do not quote the capped arm at 5% as the rebuttal.** It wins 69% there, but with median
`F = 22` and homologue rate **0.017** — it buys the win with fixed points and lands nowhere
near the hemispheric map. That contrast is the reason the `F = 0` arm exists, and the honest
version of the story is the fp=0 table above.

## The dataset

"the publicly available open dataset consisting of 88 healthy subjects' SC matrices with 90
regions from the AAL atlas", binarised at the 5% strongest edges, every graph connected.
That is `data/real/graphs/SC/` — same subjects, same parcellation. Our 5% rung is their
whole brain experiment.

## Licence / access

arXiv, open access; the preprint PDF is in `literature/`. The published version is behind
Springer.
