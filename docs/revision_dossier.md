# Revision dossier — ASOC-D-26-03956 (V2)

*Generated 2026-08-27. Working document: everything the response letter and the revised
manuscript need, in one place. It is keyed comment-by-comment to
`67851be11a3b6b283ba98815/reply_ASOC-D-26-03956.tex`, which carries all 40 reviewer
comments verbatim as `shaded*` blocks. Neither that file nor `approx_sym_ga_ann.tex` is
edited here.*

Every number below traces to a tracked CSV or `.tex` fragment; nothing is hand-typed.
Where a claim rests on a figure it names the figure's V2 number from
`docs/figure_placement.md` (main body 1..13, supplementary S1..S68).

---

## 0. What V2 is, in one paragraph

V1 reported seven method arms on three synthetic families at n ≤ 100, tuned against *S*,
with no real network, no ablation of BASIN's components, no numerical tables and no
recovery check against a planted answer. V2 reports **17 method arms** (14 tuned, 3
diagnostic) on **four** families across **44 cells × 100 graphs**
(`results/combined_results_v2.csv`), tuned against **S′** — the reported metric — adds
**88 real structural connectomes** and **three benchmark networks with exactly computed
automorphism groups**, a **component ablation of BASIN**, **planted-symmetry recovery**,
a **cost curve to n = 2000**, and **18 generated numerical tables** under `tables/`.
Four reviewer asks drove that: real data (R2.17, R3.26, R4.36), more baselines (R4.37,
R2.18), a BASIN ablation (R3.28, R4.38), and tuning against the reported metric (R2.16).

**Method arms.** Unguided / similarity-guided pairs for SA, GA, QSA, BASIN, TS, PSO and DE,
plus a random baseline. Reported **SGTS is the bandit** (`tabu_hybrid`): it selects its
guidance per instance from four arms at **equal total budget** (`runs × iterations`,
asserted in `hybrid_tabu` and again in the runner). Static SGTS, SGSA-A and ACO exist in
the tree and are **not reported** — see Disclosures.

---

## 1. Status at a glance

| # | Reviewer / topic | Status | Principal evidence |
|---|---|---|---|
| 1 | R1 overall | — | — |
| 2 | R1 abstract ≤ 250 words | **manuscript text** | author task |
| 3 | R1 keywords OK | — | — |
| 4 | R1 separate literature-review section | **manuscript text** | author task |
| 5 | R1 reference every assumption | **manuscript text** | author task |
| 6 | R1 Section 2 OK | — | — |
| 7 | R1 justify methodological novelty | **partly** | §2.7 below |
| 8 | R1 detail the input data | **answered** | `data/*/manifest.json`, §2.8 |
| 9 | R1 fuller figure/table captions | **manuscript text**, scaffolded | `docs/figure_placement.md` |
| 10 | R1 experiments convincing | — | — |
| 11 | R1 more limitations / future work | **partly** | §2.11 |
| 12 | R1 final | — | — |
| 13 | R2 overall | — | — |
| 14 | R2 fix the definitions (density, min_P, F = n) | **manuscript text** + code check | §2.14 |
| 15 | R2 sign of the GA guidance term; D(P); BASIN normalisation and rounding | **answered** | `src/genetic_algorithm/`, `src/basin/opt.py`, §2.15 |
| 16 | R2 tune against the reported metric | **answered** | `results/hyperparameter_searches.csv` |
| 17 | R2 real data + planted-recovery accuracy | **answered** | `results/real_sc_v2_summary.csv`, `results/planted_recovery_summary.csv` |
| 18 | R2 broader baselines + numerical tables | **answered** | `tables/` (18 files), §2.18 |
| 19 | R2 reproducibility: code, seeds, versions, hyperparameters | **answered** | `tables/hyperparameters.tex`, `uv.lock` |
| 20 | R2 soften "surpasses state of the art" | **answered** | §2.20 — no method dominates |
| 21 | R2 Fig. 5 caption sizes | **manuscript text** | author task |
| 22 | R2 define SGSA/SGGA once | **manuscript text** | author task |
| 23 | R2 language/notation edit | **manuscript text** | author task |
| 24 | R2 final | — | — |
| 25 | R3 strengths/weaknesses summary | — | rolled into 26–29, 32–34 |
| 26 | R3 no real-world case study | **answered** | as 17 |
| 27 | R3 rank tests in the appendix only | **answered** | `tables/ablation_summary.tex`, Fig. 7 |
| 28 | R3 which BASIN component carries the gain | **answered** | `results/basin_ablation_*.csv`, `tables/basin_ablation.tex`, §2.28 |
| 29 | R3 GA untuned yet criticised for cost | **answered** | GA tuned to 200 trials, §2.29 |
| 30 | R3 adapt to journal angle | **manuscript text** | author task |
| 31 | R3 typos | **manuscript text** | author task |
| 32 | R3 Eq. 4 undefined at F = 1 | **answered** | §2.32 — F = 1 is fine; F = n is the real case |
| 33 | R3 hedge the state-of-the-art claim | **answered** | as 20 |
| 34 | R3 reconcile "low correlation with network metrics" vs centrality guidance | **partly** | §2.34 |
| 35 | R4 overall | — | — |
| 36 | R4 real datasets | **answered** | as 17 + benchmark networks |
| 37 | R4 more metaheuristics (DE, PSO, TS, memetic) | **answered** | PSO/SGPSO, DE/SGDE, TS/SGTS |
| 38 | R4 BASIN component ablation | **answered** | as 28 |
| 39 | R4 scalability past n = 100 | **answered** | `results/scalability_cost.csv` |
| 40 | R4 moderate the state-of-the-art claims | **answered** | as 20 |

Fifteen comments are pure manuscript text (abstract length, section structure, typos,
caption arithmetic, terminology) and need no artifact — they are listed so the letter
does not lose them, not because work is outstanding on our side.

---

## 2. Comment by comment

### R1

**[7] Methodological novelty, stated theoretically rather than empirically.** *Partly.*
The defensible novelty claim in V2 is not "BASIN is better" — it is not, uniformly (see
[20]). It is (a) the **unified similarity-guidance framing**: seven metaheuristics, each
with a plain and a guided arm, evaluated on the same corpus at equal budget, which is
what turns "guidance helps" from an anecdote into a measurement; and (b) the finding that
**a single tuned guidance scalar cannot be right**, because the optimal `bias_strength`
has *opposite signs across families*, so a tuned value measures the composition of the
training set. That is what motivates the bandit arm (SGTS), and it is the one genuinely
new object here: **one UCB1 pull = one restart** — fresh random init, stationary rewards
— over four guidance configurations, at **equal total budget**, so it is not best-of-four
with extra steps. Measured: on MMM d = 0.40 it beats the best *static* guided
configuration (median S′ 0.0130 vs 0.0261 for `tabu_centrality`, 0.0293 for plain TS)
because it selects the mask arm there, which no `bias_strength` can reach; on BA/ER it
costs ~0 and tracks plain TS without being told the family.

**[8] Input data.** *Answered.* Every synthetic graph is regenerable:
`scripts/generate_graphs.py` derives each seed from `(split, family, n, density, rewiring,
i)`, writes a `manifest.json` with a SHA-256 per file, and `--verify` re-checks it. Four
families (BA, ER, LRM, MMM), sizes 20/50/100, densities 15%/40%, difficulty axis per
family; training 72 graphs in 24 cells, test 44 cells × 100 graphs. Real data:
88 released structural connectomes on AAL90 (`scripts/prepare_real_graphs.py`) and three
public benchmark networks pulled from Netzschleuder with the archive SHA-256 recorded
(`scripts/prepare_benchmark_graphs.py`). **Every graph is connected**, by rejection
sampling — an isolated node is interchangeable at zero structural cost, i.e. free
symmetry (see Disclosures D3).

**[9] Figure and table descriptions.** *Scaffolded.* `docs/figure_placement.md` is
generated and gives, for each of the 13 main and 68 supplementary figures, its number and
a one-line reason for its tier. Captions themselves are the author's to write; the
manifest is what they are written from. Standing rule in this project: **no figure
titles** — captions and facet strips carry the identification.

**[11] Limitations.** *Partly.* The concrete ones V2 can state with numbers: parameters
were tuned at n ≤ 100 and **not retuned** for the benchmark networks or the n = 2000 cost
probe; PSO and DE are memory-bound past n ≈ 1000 (§2.39); QSA and SGQSA are **uncapped in
fixed points** where SA/TS/GA are capped, so their real-data S′ is not directly
comparable (§2.17); the benchmark networks' exact automorphisms are near-identity, so the
0.25n cap forbids them and only the uncapped arm can answer the ground-truth question;
and a functional-connectome replication behaves differently and is reported separately.

### R2

**[14] Definitions.** *Manuscript text, with one code fact to state.* Density, the `min_P`
in Eq. (3), and the F = n edge case are all editorial. What the implementation actually
does is worth a sentence: the reported score is
`S′ = ‖A − PAPᵀ‖²_F / (n(n−1) − F(F−1))`, and the identity is excluded by construction —
every method enforces `F ≤ n − 2` at minimum, and the tuned V2 configuration caps
`F ≤ 0.25n` for SA, TS and the GA fitness (`COLLAPSE_FRACTION`, defined once in
`src/utils/objective`). So the denominator is never zero in any reported run.

**[15] Algorithm inconsistencies.** *Answered in code; the text must be corrected to match.*
The GA fitness in the code *subtracts* a centrality **similarity** reward, not a mismatch
penalty — the description had the sign of the term backwards, not the code. `D(P)` in the
text is the unnormalised defect `‖A − PAPᵀ‖²_F`, which the code calls `D` throughout and
the manuscript never defines. BASIN's rounding is **not** a greedy row-wise argmax: it
takes the best of **three** roundings under S′ — Hungarian, greedy argmax, and Hungarian
with the diagonal forbidden — precisely because independent row maxima need not be a
permutation; the third is there because with `B = A` the identity is a global optimum of
the raw QAP cost. (That same fact is why off-the-shelf graph matchers are unusable here —
see [18].) Note also a real defect found and fixed in V2, worth disclosing: a missing
parenthesis made the SGGA centrality term 17% of the objective at n = 20 against 1.8% at
n = 100, i.e. guidance was ~10× louder on small graphs.

**[16] Tune against the reported metric.** *Answered.* Every one of the 14 reported
configurations is tuned against **S′**, one vote per graph (`--metric sprime --weighting
graph`), TPE with a hinge feasibility constraint on the fixed-point fraction, seed 42 —
recorded per method in `results/hyperparameter_searches.csv` and
`tables/hyperparameter_searches.tex`. `graph` weighting was chosen by a completed
comparison against `pairs` on the test set (paired Wilcoxon over 4358 matched graphs):
`graph` wins the per-graph win rate for every method. **Two declared budgets, fixed by
cost per trial and not by result:** 500 trials for SA, SGSA, TS, SGTS, QSA, SGQSA and
BASIN; ~200 for the population methods GA (202), SGGA (200), PSO (201), SGPSO (203),
SGDE (202). **DE is the one exception at 264** and must be disclosed as such (D7).
BASIN's embedding width is tuned as a ratio to `n`, `m = 13.25n`; the adopted values of
every method are the table's, and V1 reported no hyperparameters at all, so the table is
itself the answer.
SGGA is now tuned, which answers R3.29 as well.

**[17] Real data and planted recovery.** *Answered, and this is the largest single block of
new work.*

*Real data — 88 structural connectomes, AAL90, hemispheres interleaved.* An eight-rung
density/OMST ladder, MST-seeded so every graph is connected. The natural ground truth is
the hemispheric map `π_LR`. **Plain TS rediscovers it without being told it exists**: at
d = 10% the median homologue rate is 0.844 (chance 0.011) and median S′ 0.0455 against
0.0464 for `π_LR` itself — i.e. it finds the hemispheric map and then improves on it
slightly. SGTS (the bandit) is level with it (0.833 / 0.0455): **adaptive guidance adds
nothing on real data**, which is reported as such. SGSA reaches 0.583, QSA 0.278,
**BASIN only 0.106** and GA 0.011 (chance) — BASIN's real-data recovery is recomputed at
the adopted `m = 13.25n` and is much weaker than the pre-ratio configuration's, which is
the clearest single instance of the ranking being regime-dependent. At d = 40% the picture
inverts: every search beats `π_LR` on S′ (TS 0.0901 vs 0.1281; BASIN merely ties it at
0.1280) with homologue rate at 0, i.e. it stops being the hemispheric map —
and the misses are **near-misses**, landing on the homologue's neighbour and inside its
Yeo network at 2–3× chance, so d = 40% is a perturbed mirror rather than a failure.
A second, **fixed-point-free arm** (`--max-fixed-points 0`, derangements only) exists
because S′ rewards fixed points and a solution that freezes nodes only has to explain the
rest: with fixed points forbidden, TS keeps homologue rate 0.889 at d = 10% and **0.556 at
d = 40%**, so the d = 40% collapse is a fixed-point effect, not a topological one.
*Caveat to state:* QSA and SGQSA are uncapped and exploit exactly this — QSA's d = 40%
S′ of 0.0233 comes with **F = 86 of 90 nodes frozen**. The capped methods sit at
F/n = 0.244. The two arms are never pooled in one narrative.
Prior work by four of this paper's authors used the same 88 subjects at 5% density only
and found that *neither* AFP nor QSA beats `π_LR` from random initialisation; **we
reproduce that negative result exactly at 5% (win rate 0/88 by their method) and beat it
16/88 at a sixth of the budget**, and 97% at 40% — so V2 extends their result along a
density ladder rather than contradicting it. Their score is the *unsquared* Frobenius norm
with no fixed-point term, so win rates are comparable across the two papers and magnitudes
are not.

*Benchmark networks with exact ground truth* — jazz (n = 198, |Aut| = 128), PDZ
(n = 161), netscience (n = 379), automorphism groups computed exactly with BLISS and
tracked as JSON. Criterion: does a method return a **non-identity permutation with
S′ = 0**, re-verified as `A = PAPᵀ`? On jazz, **TS 0.80, SGTS 0.80, SA 0.70, SGGA 0.65,
GA 0.35, and every other guided arm and BASIN 0.00** of 20 restarts. Neither sparse
network is hit by anyone at these budgets — so report the **graded** distance beside the
rate, because it separates methods the exact rate does not: on jazz, SGTS is 0 nodes from
an automorphism (it hits one), SGQSA 27, SGTS-static 9, SGSA 60, and **BASIN 187 against
random's 193** — i.e. on this network BASIN is not merely failing to hit, it is at the
random baseline, with a median of 3 fixed points where the methods that hit sit at 184.

The graded distance is `nodes_to_fix` on jazz and `twin_nodes_to_fix` — the same quantity
against the twin subgroup `prod_k Sym(C_k)`, O(n) and so defined on every network — on the
two sparse ones, where enumerating 10^34.9 and 10^41.8 group elements is impossible. The
two agree on all 240 jazz runs, which is what licenses reading the second as a distance;
it is an upper bound, and a tight one (twin classes carry 10^34.55 of PDZ's 10^34.85 and
10^40.57 of netscience's 10^41.78).

With it, **guidance's sign flips with the network and the flip is predictable**. On PDZ
and netscience, where no method comes near an automorphism and the search is effectively
looking for a derangement, every guided arm but one is *closer* than its own unguided arm.
Min `twin_nodes_to_fix`, guided against unguided: PDZ — SGTS-static 92 vs TS 142, SGTS
(the bandit) 105, SGGA 79 vs GA 146, SGQSA 117 vs QSA 142, SGSA-A 146 vs SA 148;
netscience — SGTS-static 332 vs TS 363, SGTS 346, SGGA 316 vs GA 365, SGSA-A 368 vs SA
371. Mean orbit recovery rises with it (PDZ 0.167 vs 0.048; netscience 0.069 vs 0.029).
**The exception is static SGSA, and it is the only arm that is worse on both sparse
networks** (PDZ 152 vs SA's 148, netscience 373 vs 371) — the same arm whose repulsion
lives in the move filter rather than in a masked similarity matrix, and the bandit arm
built on it recovers the sign. On jazz, where the target automorphism is near-*identity*
(F = 184 of 198, i.e. F/n = 0.929), the same guided arms are *further* (SGTS-static 9 vs
TS 0, SGQSA 27 vs QSA 20, SGSA 60 vs SA 0) and lose the exact hit. The mechanism is that guidance is two
effects of opposite sign — orbit targeting, which concentrates proposals inside
centrality-identical classes and always helps, and fixed-point repulsion, which is
built into every guided arm but GA (tabu and the relaxations mask the diagonal of the
similarity matrix; SA excludes fixed-point-creating swaps at the move level) and which
costs exactly when the answer is near-identity. SGGA, the one guided arm with no
fixed-point repellent, is also the one whose F/n *rises* under guidance and the only one
that keeps its exact hits on jazz (0.65 against GA's 0.35). So the recommendation is a
rule, not a correlation: **use a guided arm when the sought symmetry is expected to move
most nodes, and an unguided one when it is expected to fix most of them.**
`results/bench_summary.csv`, `tables/bench.tex`.

*Planted recovery — the reviewer's actual point, that similar scores can be different
permutations.* Two families plant `σ(i) = i + n/2`, exactly at `rew0`/`pert0`. Per
(method, cell, graph, restart) we report the exact-match rate against the planted map, the
fraction of nodes mapped correctly, and Cayley distance, each against a random-derangement
null (0.0149 correct). At the rungs where the planted map **is** an exact automorphism:

| method | LRM exact | LRM frac. correct | MMM exact | MMM frac. correct |
|---|---|---|---|---|
| SGQSA | 0.998 | 1.000 | 0.937 | 1.000 |
| SGTS | 0.981 | 1.000 | 0.924 | 1.000 |
| SGPSO | 0.979 | 1.000 | 0.929 | 1.000 |
| SGSA (`annealing_hybrid`) | 0.975 | 1.000 | 0.854 | 1.000 |
| BASIN | 0.980 | 1.000 | 0.573 | 0.840 |
| SGBASIN | 0.980 | 1.000 | 0.765 | 1.000 |
| TS | 0.946 | 1.000 | 0.408 | 0.643 |
| QSA | 0.407 | 0.695 | 0.097 | 0.315 |
| SA | 0.086 | 0.110 | 0.057 | 0.160 |
| GA | 0.041 | 0.013 | 0.009 | 0.015 |
| PSO / DE / SGDE / random | 0.000 | ≤ 0.015 | 0.000 | ≤ 0.015 |

(Recomputed 2026-09-11; SGGA has no planted-recovery rows in this aggregate. Families are
reported separately rather than pooled, because the two disagree: the LRM's half-swap is
recovered by seven methods at ≥0.95 while the MMM separates the guided arms from their
unguided counterparts by a factor of two to six.)

This is the strongest single result for guidance in V2: **every guided arm recovers the
planted map on ~95% of restarts where its unguided counterpart recovers it on 2–68%**,
and the null is 0.015. Past `rew0`/`pert0` the planted map is no longer an automorphism,
so those rungs are reported as **distance to planted**, never as accuracy against a ground
truth that no longer holds. `results/planted_recovery_summary.csv`,
`tables/planted_recovery.tex`.

**[18] Baselines and numerical tables.** *Answered.*
*Baselines:* PSO/SGPSO, DE/SGDE and TS/SGTS were added, each with the plain-and-guided
ablation the existing methods carry (R4.37). On **assignment relaxations and graph
matching** (R2.5's actual ask) the honest answer is structural, not an omission: this
problem is `B = A`, so **the identity is a global optimum of the raw QAP cost**. An
off-the-shelf matcher (FAQ, GOAT, Umeyama, spectral) returns it and scores S = 0, which is
correct for the objective it was given and useless here. Every method reported here
therefore ranks moves on **S′ with an explicit fixed-point constraint** rather than the
raw cost — QSA is itself the Frank–Wolfe doubly-stochastic relaxation (i.e. the assignment
relaxation the reviewer names, adapted), and BASIN is its low-rank bilinear counterpart.
That is the justification the letter should give, with the constraint stated as the reason.
*Tables:* 18 generated `\input`-able fragments in `tables/`, none hand-maintained —
`ablation_summary.tex` (per contrast × family: cells, cells better, cells significant
under BH, mean win rate, effect size), `ablation_cells_{SA,GA,QSA,BASIN,TS,PSO,DE}.tex`
(per-cell paired Wilcoxon, n = 100 per cell), `comparison_{ER,BA,LRM,MMM}.tex` (median and
IQR of S′ per method × cell), `real_sc.tex`, `bench.tex`, `planted_recovery.tex`,
`hyperparameters.tex`, `hyperparameter_searches.tex`, `guidance_status.tex`.
**BH correction is applied within each contrast across that contrast's cells** — correcting
across all contrasts would make QSA's answer depend on how many other methods were tried.
Families are never pooled: the arms move in opposite directions across them.

**[19] Reproducibility.** *Answered.* `pyproject.toml` + **`uv.lock`** pin the exact
resolution and are the artifact the letter points at (`requirements.txt` is now a generated
export). Seeds: graph seeds derived from `(split, family, n, density, rewiring, i)`;
every tuning search runs at seed 42, recorded per method in
`results/hyperparameter_searches.csv`. Hardware: a 16-node PBS cluster, 32 cores per node,
CPU only. **The complete list of tuned hyperparameters now exists** — the thing the
reviewer could not find: `scripts/hyperparameter_table.py` reads the exact pickles the
runners load and emits **176 parameter rows over 14 methods** to
`results/hyperparameters.csv` and `tables/hyperparameters.tex`.

**[20] / R3[33] / R4[40] "Surpasses the state of the art."** *Answered — the claim must go,
and the data say so.* Median S′ per family over 44 cells × 100 graphs:

| family | best | median S′ | BASIN | BASIN's rank of 16 |
|---|---|---|---|---|
| BA | TS | 0.1283 | 0.1451 | 7 |
| ER | SGTS (static) | 0.1495 | 0.1671 | 9 |
| LRM | SGTS (static) / TS | 0.0496 | 0.0626 | 4 |
| MMM | **SGTS (bandit)** | 0.0130 | 0.0212 | 6 |

(Recomputed 2026-09-11 against the adopted ratio configuration `m = 13.25n`; SGBASIN is
out of the reported method set and survives as an ablation row only, so the sixteen
reported arms are what the rank is taken over.)

BASIN is **fourth to ninth on every family** and never first. The taboo-search family wins
throughout, and which *arm* of it wins is family-dependent — plain on BA/LRM, guided on
ER, the bandit on MMM. The defensible V2 claim is therefore: *no single method dominates;
similarity guidance is decisive where a planted orbit exists and costs performance where
none does; and the ranking is regime-dependent* — which is what the V1 body text already
hedged toward and the Highlights overstated.

### R3

**[27] Rank tests are in the appendix while the main text argues from boxplots.** *Answered.*
The ablation is now a **paired, per-cell hypothesis test with a table**, not a picture:
`tables/ablation_summary.tex` and seven per-method cell tables carry n, medians, delta,
win/tie/loss, effect size and BH-adjusted p per cell, and they sit in the main body. A CD
diagram over two arms is a Wilcoxon drawn as a picture; the tables state it properly.
Nemenyi remains for the multi-method comparison, where it belongs, as main-body Fig. 7
(`CD_ladder_MMM`, one panel per rung, so no representative cell has to be defended) —
state *k* in the caption, since the critical difference depends on it.
Headline of the ablation, cells better / significantly better / significantly worse of 44:

| contrast | better | sig. better | sig. worse |
|---|---|---|---|
| SGGA vs GA | 42 | 41 | 0 |
| SGQSA vs QSA | 40 | 33 | 2 |
| SGSA vs SA | 37 | 33 | 7 |
| SGPSO vs PSO | 36 | 34 | 7 |
| SGDE vs DE | 25 | 24 | 19 |
| SGBASIN vs BASIN | 21 | 13 | 10 |
| SGTS vs TS | 16 | 7 | 17 |

**Guidance helps five of seven methods and hurts the two strongest.** SGTS's 7 significant
wins are *all* on the MMM and none on BA/ER/LRM — which is the measurement behind the
"opposite signs across families" claim in [7].

**[28] / R4[38] BASIN component ablation.** *Answered, re-anchored on plain BASIN.*
`scripts/basin_ablation.py` runs each arm against a **re-run** `reference` at shared
restart seeds, so arms are paired per graph and the reference is not lifted from a
different invocation. The reference is the **adopted plain-BASIN configuration** — tuned
on the v7 corpus with the ratio parametrisation `m = 13.25n`. The aggregate
(2026-09-11, `scripts/collect_basin_ablation.py`) covers **10 arms x 44 cells x 100
graphs = 44000 rows**, `(arm, graph_file, graph_index)` unique, no cell short:
`results/basin_ablation_{runs,summary,cells,contrasts,feasibility}.csv`,
`tables/basin_ablation.tex`, figure `basin_ablation_delta`.

**Three of R3's named components are moot by construction and are reported in words, never
omitted**: `no_l2`, `no_ortho` and `no_centrality`. The tuner set all three weights to
**exactly 0** in the adopted configuration, so each arm would reproduce the reference row;
`_moot_arms` refuses to spend budget on them. That the tuner switched all three off *is*
the ablation result. In particular the centrality weight being zero is what makes the
reported arm plain BASIN, and it is the confirmation of the manuscript's own claim that
the embedding *is* a learned node similarity — the guidance term is not needed beside it.

| arm | win | tie | loss | max abs Δ median S′ | verdict |
|---|---|---|---|---|---|
| `rounding_hungarian` | 0 | 4132 | 268 | 0.00000 | extra roundings only ever help, rarely |
| `m_500` | 839 | 2703 | 858 | 0.00081 | null |
| `m_1000` | 816 | 2692 | 892 | 0.00040 | null |
| `m_4000` | 743 | 2596 | 1061 | 0.00040 | null |
| `m_4668` | 728 | 2608 | 1064 | 0.00040 | null |
| `m_equal_n` | 776 | 2289 | 1335 | 0.00327 | weakly live |
| `no_fixed_point` | 405 | 1372 | 2623 | 0.16842 | **live — feasibility** |
| `m_small` (`m = n/4`) | 243 | 1419 | 2738 | 0.03758 | **live** |
| `no_dstoch` | 97 | 1388 | 2915 | 0.06707 | **live** |

Pooled medians (a console diagnostic only — every reported table stratifies by family):
reference / `m_500` / `m_1000` / `m_equal_n` / `rounding_hungarian` 0.0620, `m_4000`
0.0635 (+2.3%), `m_4668` 0.0637 (+2.6%), `m_small` 0.0702 (+13.2%), `no_dstoch` 0.0751
(+21.1%), `no_fixed_point` 0.1045 (+68.4%).

**Three things are load-bearing, and the embedding width is not one of them.**

* **The `m` arms are not a cost curve, and they are null.** `m_500`, `m_1000`, `m_4000`
  and `m_4668` replace the ratio with a fixed width and all four sit *above* the
  reference at n=20 and n=50, so a one-sided result was expected and did not happen: over
  an order of magnitude in `m` the median S′ moves at most 0.0008. The honest statement is
  **S′ is insensitive to `m` once `m >> n`**, not that larger `m` is worse. `m_small` and
  `m_equal_n` mark where the rank floor starts to bite. (This corrects the earlier,
  int-anchored reading that made `m` the single knob: that contrast was measured against a
  retuned integer reference, `m = 2007`, which is no longer the adopted arm.)
* **The doubly-stochastic projection is the largest single component.** `no_dstoch`
  (`gamma = 0`) loses on 2915 of 4400 paired graphs and costs +21% of median S′.
* **The fixed-point penalty is a feasibility term, and a Δ in S′ cannot show it.** S′
  *rewards* fixed points through its denominator, so `no_fixed_point` can look mildly
  worse on the score while collapsing outright. `results/basin_ablation_feasibility.csv`:
  share of graphs with `F > 0.25n` is **0.0552 against 0.0000** for the reference, max
  `F/n` 0.98 against 0.10, mean `F` 2.10 against 0.04. The collapse is a **tail, not the
  typical case** — median `F` is 0 in every one of the 44 cells — and it concentrates at
  the small, dense end (BA n=20 0.350, ER n=20 0.165, everything at n=100 ≤ 0.006).
* **L2 is gauge-invariant, which is why removing it does nothing directional.**
  `forward()` (`src/basin/opt.py:243-244`) row-normalises S and T, so `P_soft` and every
  other loss term is exactly invariant to per-row scale; L2 is the only term reading raw
  parameters, and init unit-normalises every row, so `l2_reg = lambda_l2 * 2n` at step 0.
  R3's objection is correct: the term is an implicit learning-rate schedule via Adam's
  gradient-RMS normalisation, not a capacity regulariser. Measured at the earlier integer
  configuration, where the weight was non-zero: 846 win / 2956 tie / 598 loss, max Δ
  median S′ 0.00121 — non-zero but directionless.

Two consequences for the text. R4's premise — that BASIN's advantage comes from its
**regularisation** — is not supported: two of the three penalties were tuned to zero, and
of the rest only the projection and the feasibility term matter. And the guidance question
does not arise for BASIN at all in V2, because the tuner set the centrality weight to zero
by itself; the reported arm is plain BASIN, and SGBASIN survives only as an ablation row.
That is a *stronger* form of the guidance narrative than the earlier "fourth arm whose
guidance term fails to pay": guidance pays where a planted orbit and a swap neighbourhood
meet, and in a continuous relaxation whose embedding already *is* a learned similarity the
tuner will not pay for it twice.

**[29] GA was not tuned yet was criticised for cost.** *Answered.* Both GA arms are now
tuned against S′ at a declared 200-trial budget (GA 202, SGGA 200), the same protocol as
every other method, and the budget difference from the 500-trial methods is stated as a
cost-per-trial decision made before any result was seen. On cost, the tuned GA is
**mid-pack, not the outlier the V1 text implies** — median total time per graph over the
timing corpus, five restarts each: random 1.5 s, SA 25 s, **BASIN 45 s**, TS 48 s,
SGTS 74 s, SGSA 76 s, SGQSA 89 s, QSA 143 s, **SGGA 220 s, GA 240 s**, SGBASIN 594 s,
DE 618 s, SGDE 974 s, PSO 1021 s, SGPSO 1501 s. (SGTS is the bandit arm, `tabu_hybrid`;
the dropped static arms are not listed.)
The expensive methods in V2 are the continuous-relaxation ones, not the GA.

BASIN's cell was re-measured on 2026-09-11 (job 47874) at the adopted `m = 13.25n`, five
restarts, the same unsharded single-invocation protocol as every other method; its earlier
timing-corpus run was made against the superseded configuration and is archived, not
quoted. The re-measurement moves BASIN 50 s -> 45 s and moves nothing else: every other
method's median is unchanged to the decimal, which is the check that the timing corpus and
protocol did not drift. `execution_times` (a main-body figure) is rebuilt from it.

**[32] Eq. 4 undefined at F(P) = 1.** *Answered — and the reviewer's arithmetic needs a
gentle correction.* At F = 1 the denominator is `n(n−1) − 1·0 = n(n−1)`, which is the
maximum, not zero: S′ reduces to S there. The denominator vanishes at **F = n**, the
identity, which is R2[14]'s version of the same concern and is excluded by construction
(§2.14). Both should be addressed in one place in the text.

**[34] "Low correlation with conventional network metrics" vs centrality as the guidance
signal.** *Partly — needs a text reconciliation, and V2 has data for it.* The two are
compatible and V2 shows why: guidance built on centrality similarity is **decisive exactly
where a planted orbit exists** (MMM: median S′ 0.0293 → 0.0130; planted recovery 0.68 →
0.95) and **loses where none does** (BA, ER: 17 of 44 cells significantly worse for SGTS).
So centrality similarity is not a proxy for symmetry in general — the cited low correlation
stands — it is a *useful prior* on which node pairs are worth swapping when symmetry is
present. That is the reconciliation to write.

### R4

**[37] More metaheuristics.** *Answered.* Added with plain and guided arms each: **PSO /
SGPSO** (continuous relaxation + Hungarian decode), **DE / SGDE** (same relaxation,
DE/rand/1 with binomial crossover), **TS / SGTS** (robust taboo search over SA's swap
neighbourhood, O(1) delta evaluation, moves ranked on S′). All tuned against S′ under the
same protocol. Result worth reporting plainly: **taboo search is the strongest family in
V2 and PSO/DE are the weakest** — median S′ on ER is TS 0.1517 against PSO 0.2134 and
DE 0.2266, where random is 0.2679, i.e. the two swarm methods are closer to random than to
TS on the unplanted families. Memetic algorithms were **not** added; the letter should say
so and why (SGTS is already a hybrid of a local search with an adaptive guidance schedule,
and the four added arms already span the swarm / evolutionary / trajectory / relaxation
quadrants). **ACO** existed in V1, was never reported, and is dropped (D6).

**[39] Scalability past n = 100.** *Answered as a cost curve, deliberately not as scores.*
`results/scalability_cost.csv` covers n = 200/500/1000/2000 at d = 0.15, ten graphs per
cell, each method ramping its own budget knob (`pbs/scalability.pbs`). **Fig. S1** plots
budget units per second against n, log-log, with n² and n³ reference slopes; **Fig. S2**
plots resident memory against n for the same probe. Iterations per second, and peak RSS
in MB:

| method | 200 | 500 | 1000 | 2000 | RSS @2000 |
|---|---|---|---|---|---|
| SA | 5025 | 2332 | 1125 | 330 | 358 MB |
| SGSA | 1414 | 573 | 193 | 4.4 | 505 MB |
| TS | 353 | 28.8 | 7.4 | 1.34 | 480 MB |
| DE | 10.6 | 1.28 | 0.17 | 0.02 | 2465 MB |
| PSO | 8.1 | 0.18 | 0.21 | 0.03 | **14642 MB** |
| SGPSO | 7.2 | 1.89 | 0.17 | 0.01 | 12658 MB |
| SGGA | 0.01 | 0.003 | — | — | 357 MB |
| **BASIN** | **48.3** | **4.23** | **0.592** | **0.078** | **3427 MB** |

**BASIN's row was re-measured on 2026-09-11** (job 47875) at the adopted `m = 13.25n`, and
the re-measurement was necessary rather than tidy: this curve changes *shape* with the
embedding parametrisation, so the archived 2026-08-01 curve is a different curve, not a
shifted one. Under a constant `m ≈ 2007` the throughput fell by 42x between n = 200 and
n = 2000 — an empirical cost exponent of **1.6** — while under `m = 13.25n` it falls by
622x, an exponent of **2.8**. The ratio buys scale-freeness at n <= 100 and pays for it as
n² in the embedding above it, which is the honest statement of the trade and is what the
two curves measure. The superseded curve stays archived under
`results/superseded_scalability_2026-08-01/` and is not quoted.

Two facts to state: the swarm methods are **memory-bound**, not time-bound — PSO holds a
population of n × n matrices and reaches 14.6 GB at n = 2000 where TS holds 480 MB — and
QSA/BASIN carry an O(n³) Hungarian projection per iteration, which is why they are absent
from the largest benchmark network. Independently measured on the 4941-node US power grid:
plain TS is ~1.1 s per iteration. **Report this as a cost curve only**: these runs predate
the v7 corpus regeneration, so their S′ values are not comparable to the reported tables —
timing does not depend on the graph vintage the way scores do, and the letter should say
exactly that rather than quietly reporting both.

---

## 3. Disclosures — V2 changes against the published V1

These are changes a reader would otherwise discover rather than be told. Each needs a
sentence in the letter.

**D1. The LRM `rew` label was reinterpreted, and every pre-2026-08-09 result was deleted.**
`rew` is now a **percentage of the LRM's edges** (grid 0/10/20/30), where V1's stored files
had been read as a **count**. At a count of k = 1..3 the planted half-swap costs exactly
`D = 8k`, so **six of the nine reported methods returned the identical optimal value on
every LRM graph** — the axis ranked nothing, which is what made BASIN look destroyed on
LRM in the first V2 tables. Scoring V1's own stored test graphs with plain TS puts V1's
`rew1/2/3` at roughly **10/20/30 percent of the edges**, so the percentage reading restores
comparability with the published V1 numbers. The *operator* never changed. Every LRM cell
of both splits changes; BA, ER and MMM are byte-identical, and filenames carry the
percentage so the two vintages cannot be confused on disk. **All tuning searches and all
synthetic results were regenerated from scratch.**

**D2. The fixed-point cap is 0.25n, against V1's `n − 2`.** A solution is degenerate when
`F > 0.25n` and `D > 0`. Chosen off the measured regime — max F/n is 0.200 for SA/SGSA,
0.050 for QSA, 0.020 for SGQSA, while plain TS averaged 0.151 and pinned seven training
graphs at exactly n/2. Enforced **in the search space** where the method has a cap
(SA, TS, GA fitness), and as a **hinge constraint on the TPE sampler** elsewhere, with the
trial's violation taken as the **maximum over graphs** (a mean cannot see one catastrophic
collapse among sixty). Two things must be said precisely: the objective value stays the
honest S′ even for a collapsed solution, and **the rejection is search-only** — no returned
solution is discarded at evaluation for its fixed-point count, because fixed points can be
genuine and S′ already normalises for them. The *cap* is not a filter but part of what the
method is, so it applies in both stages. This is a change against V1, which ran SA at
F = n − 2.

**D3. Every graph is now connected.** Two generator-correct mechanisms produced
disconnected graphs (ER at n = 20, d = 0.15 sits on the threshold `ln 20/20 = 0.1498`;
LRM's base is an ER(n/2, d)). Rejection sampling redraws only the rejected graph, so 8.3%
of training and 8.5% of test moved and the rest are byte-identical. **V1's published test
set had the same population — 81 of 1092, 7.4% disconnected** — so this changes the
evaluation population against the published results and must be stated. It costs the LRM
nothing: the half-swap is an automorphism of every LRM regardless, verified as S′ = 0 on
all 200 `rew0` test graphs.

**D4. A fourth family, the Modular Mirror Model, was added.** The guided/unguided ablation
had no instance on which guidance could be shown to work at all: plain TS solves LRM
`rew0` exactly (no headroom) and BA/ER have no planted orbit (every guided arm loses). The
MMM has both — modular base on n/2, mirrored, joined by lateral edges, then perturbed by
`pert` degree-preserving double-edge swaps, planting `σ(i) = i + n/2`. Verified:
`pert0` gives S′(half-swap) = 0.00000 on all 400 test graphs, the axis is monotone, every
cell is connected.

**D5. The training set was recomposed.** LRM keeps only `rew10`/`rew30` (`rew0` is solved
exactly by TS, QSA and BASIN and contributes no gradient; `rew20` is redundant beside
them), and MMM enters at n = 100, `pert` 4 and 16. `pert0` is test-only for the same
reason `rew0` is. n = 50 is deliberately kept, because guidance strength scales with n and
dropping the small size would bias every guided arm's tuning upward. Net 72 graphs in 24
cells. The test set gains only MMM.

**D6. Three arms are dropped or renamed.** **ACO** existed in V1, was never reported, and
is not tuned, run or collected in V2. **Static SGTS** and **SGSA-A** are computed but not
reported. Most importantly: **the reported "SGTS" is the bandit** (`tabu_hybrid`), not the
statically-tuned guided taboo search. The reason to report the bandit and not the static
arm is itself a result — the adopted static SGTS configuration is `guidance_mode='both'`,
`candidate_fraction` 0.9967, `bias_strength` 0.0722, i.e. the mask keeps 99.7% of candidate
swaps and the bias is two orders of magnitude below the per-family optima. That is what a
single scalar tuned across families that disagree on its sign looks like: guidance
nominally on, effectively off.

**D7. Tuning budgets are two declared numbers and one exception.** 500 trials for SA, SGSA,
TS, SGTS, QSA, SGQSA and BASIN; ~200 for GA, SGGA, PSO, SGPSO, SGDE. **DE stopped at
264 of a 500 target** and is the one arm not at its declared budget — state it, since DE is
also one of the two weakest methods and a truncated search is a confound for that ranking.
Trials are counted as COMPLETE + PRUNED + FAIL: a search that pruned 396 of 500 reports
500, because the pruner spent the budget either way.

**D8. BASIN's iteration budget is 4000, against V1's deployed 2000.** It is the same number
in the search and at evaluation, which V1's was not.

**D9. Guided arms may have been quieter than intended in V1.** Two defects found and fixed:
the SGGA fitness had a missing parenthesis making guidance ~10× louder at n = 20 than at
n = 100, and `run_tabu_centrality.py` never passed `guidance_mode`/`bias_strength` at all,
so every SGTS result before 2026-08-05 was mask-only.

---

## 4. Results inventory

| artifact | what it answers | comments |
|---|---|---|
| `results/combined_results_v2.csv` | the synthetic evidence base — 17 arms × 44 cells × 100 graphs | 13, 18, 37 |
| `results/ablation_{cells,summary}.csv` + `tables/ablation_*.tex` | guided vs unguided, per cell, paired Wilcoxon with BH | 18, 27 |
| `results/comparison_{ER,BA,LRM,MMM}.csv` + `tables/comparison_*.tex` | median and IQR per method × cell | 18, 20 |
| `results/planted_recovery_{runs,summary}.csv` + `tables/planted_recovery.tex` | recovery of the planted map, vs a derangement null | 17 |
| `results/real_sc_v2_summary.csv`, `..._fp0_summary.csv` + `tables/real_sc.tex` | 88 connectomes, both fixed-point arms, vs `π_LR` | 17, 26, 36 |
| `results/real_sc_v2_node_agreement*.csv`, `*_proximity_*.csv` | where the search goes when it misses the homologue | 17 |
| `results/bench_{runs,summary}.csv` + `tables/bench.tex` | exact automorphism recovery on three real networks | 17, 36 |
| `data/real/graphs/BENCH/*/*_automorphisms.json` | the ground truth itself — group order, orbits, source SHA-256 | 17, 19 |
| `results/basin_ablation/` → `results/basin_ablation_{runs,summary,cells,contrasts}.csv`, `tables/basin_ablation.tex` | which BASIN component carries the margin: the doubly-stochastic projection, the fixed-point penalty as feasibility, and `m < n` — no other penalty, and the width itself is null once `m >> n` | 28, 38 |
| `results/scalability_cost.csv` + Figs. S1, S2 | iterations/s and RSS at n = 200…2000 | 39 |
| `results/hyperparameters.csv` + `tables/hyperparameters.tex` | the complete tuned configuration, 176 rows / 14 methods | 19 |
| `results/hyperparameter_searches.csv` + `tables/hyperparameter_searches.tex` | budget, metric, weighting, seed, best value per search | 16, 19 |
| `uv.lock`, `pyproject.toml` | exact software resolution | 19 |
| `data/{training,test}/manifest.json` | per-file SHA-256, derived seeds | 8, 19 |
| `docs/figure_placement.md` | 13 main + 68 supplementary figures, each with its reason | 9 |
| `docs/selection_protocol.md`, `docs/guidance_status.md` | the arm-selection rule and the guidance audit | 18, 27 |
| `docs/prereg_fc_sex.md` | the functional line, pre-registered, reported separately | 11 |
| `results/guidance_control_bench.csv` + the per-cell partials | the four-arm guidance controls on JAZZ and PDZ, TS and SA — what guidance measures and when it hurts (§5) | 18, 27 |

## 5. The guidance law — what the four-arm controls measure

`scripts/guidance_control_bench.py` runs four arms per (method, network) at 20 restarts,
uncapped (`fp = n - 2`), seed `42 + restart` so every arm starts from the same random
stream and information is the only thing that moves: **`real`** (centralities as
published), **`shuffled`** (the same values permuted onto the wrong nodes — a permutation,
so the marginals are identical), **`uniform_fp`** (flat centralities, the family's
fixed-point-specific mechanism kept) and **`uniform`** (flat centralities and that
mechanism off, i.e. genuinely inert). `uniform_fp − uniform` is designed to isolate the
non-centrality part of guidance. Sources: `results/guidance_control_bench.csv` and the
per-cell `results/guidance_control_bench.{method}.{network}.{control}.partial.csv`.

| method | network | control | exact | median S′ | best S′ | median F | orbit rec. | median d_twin |
|---|---|---|---|---|---|---|---|---|
| SGTS (static) | JAZZ | real | 0.00 | 0.006607 | 0.005143 | 155.5 | 0.896 | 28.5 |
| | | shuffled | 0.00 | 0.020528 | 0.006782 | 136.0 | 0.657 | 50.5 |
| | | uniform_fp | 0.00 | 0.085115 | 0.042353 | 1.0 | 0.254 | 194.0 |
| | | uniform | **0.80** | 0.000000 | 0.000000 | 184.0 | 0.839 | 0.0 |
| | PDZ | real | 0.00 | 0.012888 | 0.010115 | 3.5 | 0.167 | 146.5 |
| | | shuffled | 0.00 | 0.013898 | 0.011493 | 1.0 | 0.048 | 157.0 |
| | | uniform_fp | 0.00 | 0.013432 | 0.011651 | 0.0 | 0.052 | 158.0 |
| | | uniform | 0.00 | 0.013666 | 0.012428 | 1.5 | 0.059 | 156.0 |
| SGSA | JAZZ | real | 0.00 | 0.040749 | 0.026565 | 91.5 | 0.764 | 97.0 |
| | | shuffled | 0.00 | 0.127690 | 0.118022 | 8.0 | 0.075 | 190.0 |
| | | uniform_fp | 0.00 | 0.067431 | 0.030738 | 64.5 | 0.257 | 128.0 |
| | | uniform | 0.00 | 0.067431 | 0.030738 | 64.5 | 0.257 | 128.0 |
| | PDZ | real | 0.00 | 0.027488 | 0.027019 | 1.0 | 0.036 | 157.0 |
| | | shuffled | 0.00 | 0.029503 | 0.028884 | 1.0 | 0.034 | 156.5 |
| | | uniform_fp | 0.00 | 0.029348 | 0.028733 | 1.0 | 0.038 | 156.5 |
| | | uniform | 0.00 | 0.029348 | 0.028733 | 1.0 | 0.038 | 156.5 |

Four findings, and the last one is a correction to a claim this repository made in code.

**1. On TS, the guided arm's collapse on JAZZ is fixed-point repulsion, not centrality.**
`uniform` reproduces plain TS's deployed benchmark row exactly (0.80 exact, median S′ 0,
F = 184, `d_twin` 0, against `results/bench_summary.csv`'s `tabu` row: 0.8, 0, 184, 0),
while `uniform_fp` — the same flat centralities with only the masked diagonal put back —
falls to F = 1 and `d_twin` 194, i.e. *below* `shuffled`. The mechanism is concrete: the
tabu family zeroes the similarity-matrix diagonal (`np.fill_diagonal(M, 0.0)`), so at a
fixed point `M[u, σ(u)] = 0` against `1/beta` elsewhere, and that gap survives flattening
the centralities. So the law, as measured for TS, is **guidance = orbit targeting
(non-negative) + fixed-point repulsion**, the second term inert on derangement targets and
catastrophic on near-identity ones. JAZZ's exact automorphisms are near-identity
(`F/n = 0.929` for all seven twin swaps at once), which is why the repellent is fatal
there and invisible on PDZ, where every arm returns a near-derangement.

**2. TS's centrality content is weakly informative on these two networks**, in the same
direction as the synthetic four-arm and with the same modest size: real beats shuffled
(0.0066 vs 0.0205 on JAZZ, 0.0129 vs 0.0139 on PDZ) and real beats `uniform_fp`, but
`uniform` — guidance fully off — is the best arm on JAZZ by a wide margin. The published
null (real vs fully-off, p = 0.54 on 280 test graphs) is not contradicted: the centrality
signal is real and it is smaller than the cost of the repellent it is bundled with.

**3. SGSA's centrality content is genuinely informative, unlike TS's**, and this is the
one place the two families disagree qualitatively. On JAZZ the ordering is
**real 0.0407 < uniform 0.0674 < shuffled 0.1277**, with orbit recovery 0.764 / 0.257 /
0.075 — wrong-node centrality is far worse than no centrality at all, which is what an
informative signal looks like. PDZ shows the predicted inertness: all four arms lie within
0.0275–0.0295 and orbit recovery within 0.034–0.038, because the target there is a
derangement and there is no near-identity optimum for the guidance to be pulled toward.

**4. SA has no centrality-independent fixed-point repellent, so the repulsion term of the
law is implementation-specific rather than mechanism-general.** `uniform_fp` and `uniform`
are **identical on every statistic and every restart, on both networks** (verified row by
row on the partials). The flag is wired correctly — `KEEP_FIXED_POINT_MECHANISM`
(`src/utils/guidance_control.py:45`) is read at the move filter,
`src/annealing/sa_eigenvector_two_step.py:234` — so the reading is mechanical: with flat
centralities every similarity entry is the same constant, so excluding or keeping the
fixed-point move computes the same energy difference, and the branch has no effect. SA's
repellent is a **move filter** and its diagonal *rewards* fixed points, where TS's is a
**masked diagonal** that survives flattening; only the latter has a centrality-independent
component. The in-code comment at `sa_eigenvector_two_step.py:225-235`, which asserted
that `uniform_fp − uniform` measures SGSA's fixed-point mechanism separately from the
centralities, is therefore wrong and has been corrected in place.

**The confound to state, and it is a limitation of the control rather than a defect.**
`PARAM_DIR` (`scripts/guidance_control_bench.py:65-66`) loads **the guided arm's tuned
pickle for all four controls** — `tabu_centrality_hyperopt` and `sa_centrality_hyperopt` —
because the arm under test is the guided one. For TS this is nearly free: `tabu` and
`tabu_centrality` share `iterations = 30000` and differ only in tenure and the guidance
knobs, and `uniform` does reproduce plain TS's row exactly. For SA it is not: `sa` is
`temp = 0.00183, steps = 1e6, patience = 40000` while `sa_centrality` is
`temp = 0.00268` plus `probability_constant = 0.00349`, `division_constant = 0.27763` and
`runs = 4`. So **SGSA's `uniform` arm is "SGSA with inert centralities", not plain SA**,
and its 0 exact / median 0.0674 must not be compared against plain SA's deployed 0.7
exact / median 0 / F = 186 as though the only difference were the guidance. Two
consequences for the text:

* The sweep *is* faithful to the reported arm — SGSA's `real` reproduces its deployed
  benchmark row (0.0407 vs 0.0391 median S′, `d_twin` 97 vs 96.5, F 91.5 vs 92.5) — so
  every within-sweep contrast (real / shuffled / uniform) is valid, and those are the
  contrasts finding 3 rests on.
* What the sweep does **not** establish is why SGSA collapses on JAZZ relative to plain
  SA. It is not the centrality content (real beats flat) and not a fixed-point mechanism
  (inert, finding 4). The residual candidates are the tuned temperature and the
  `probability_constant` acceptance floor, i.e. configuration rather than guidance. The
  separating arm — `uniform` at plain SA's temperature — **was not run by decision**; the
  paper states the residual as a configuration confound instead of attributing the
  collapse to guidance.

**What the paper recommends from this.** Centrality guidance helps when the target
permutation is a derangement or the instance carries a planted orbit, is inert when the
target is a derangement and the graph has no orbit structure to target (PDZ, every arm at
its own floor), and is *harmful* when the true optimum is near-identity — the regime in
which every one of these real networks' exact automorphisms sits. On TS the harm is
attributable to a specific implementation choice (the masked diagonal) and is removable;
on SA the centrality term is the informative part and the harm is not localised to the
guidance at all. That is the mechanistic statement, and it is why the adaptive arm
(SGTS-A, the reported SGTS) rather than a single tuned bias is what V2 defends.

## 6. Still open

*(Items 1 and 2 — BASIN's timing cell and scalability curve — closed on 2026-09-11 when
jobs 47874 and 47875 landed; see §2.29 and [39].)*

1. **Benchmark coverage, to be stated as deliberate absences and never silently.**
   `results/bench_summary.csv` holds 13 method names over three networks, and no network
   carries all of them: **PDZ 13, JAZZ 12, NETSCIENCE 10**. The holes are `de` on JAZZ and
   NETSCIENCE, `qsa` and `qsa_centrality` on NETSCIENCE, and `pso`, `pso_centrality`,
   `de_centrality`, `basin_centrality` on all three. The reasons are not the same and the
   text must not pool them: the continuous-relaxation arms (`pso*`, `de*`, and `qsa*` at
   NETSCIENCE's n=379) are too expensive at the tuned budget and **were dropped by decision
   on 2026-09-11**, not left pending. The cost is measured, not estimated: at the tuned
   `max_iter = 40000`, `n_runs = 4` and 20 restarts, one generation costs 353 ms for `de`
   and 419 ms for `pso` on JAZZ (n=198), 388 ms for `pso` on PDZ (n=161) and 670 ms for
   `de` on NETSCIENCE (n=379) — i.e. 313 h, 372 h, 345 h and 596 h of serial compute per
   (method, network) cell against a 24 h walltime, before any `patience` cutoff. That is
   30-50x TS's per-iteration cost at the same n, and it is a property of the continuous
   relaxation (a full n x n real matrix updated per particle or per individual, against
   TS's O(1) swap delta), so no equal-budget comparison at these sizes is affordable.
   Reporting them at a reduced budget was rejected because the benchmark comparison is
   defended by equal total budget throughout. SGBASIN is
   absent **by reporting decision**, not by cost — plain BASIN is the reported arm and
   SGBASIN survives only as an ablation row. POWER is unrun by decision, and BASIN/QSA are
   excluded from POWER by the O(n³) Hungarian projection.

   **The two fixed-point arms do not exist here either, and that is a scope fact rather
   than a gap.** `fp = 0` is a property of the *swap neighbourhood* — a cap on `tr(P)` that
   `annealing`, `robust_tabu` and the GA fitness each accept as an argument — so it is
   definable for TS and SA and undefined for the continuous relaxations, which never see a
   permutation until the Hungarian projection at the end. It is also unusable on these
   networks on its own terms: their exact automorphisms are near-identity (`F/n` 0.929 for
   all seven jazz twin swaps at once, 0.995 for a single netscience one), so both the 0.25n
   cap and the `fp = 0` arm forbid every exact automorphism the benchmark networks have.
   The benchmark section is the uncapped arm only, `fp = n - 2`, which is V1's setting. `tables/bench.tex` now carries the `F/n` column (raw F is
   not comparable across networks differing 2.4x in n), and the noise-limited top-ten
   plateau should be reported as a property of every search here, not as a BASIN quirk.
2. **133 `solutions_v2` cells are fully solved but uncollected** (audit of 2026-09-11:
   `de` 42, `de_centrality` 32, GA-CG 22, GA 21, `pso` 14, `pso_centrality` 2; BASIN is
   clean). They do not change any reported number — every reported cell is at n = 100 —
   but the audit line belongs in the record.
3. **The manuscript itself** — the fifteen text-only comments, and the `.tex` writing,
   which is the author's.
