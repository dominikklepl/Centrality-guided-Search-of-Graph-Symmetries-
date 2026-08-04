---
id: data-01
title: Both splits are now conditioned on connectivity; V1 was not
reviewers: []
type: data
effort: medium
blocks: [text-07, repro-01, analysis-01, compute-01, compute-04, compute-10]
status: generator fixed and data regenerated 2026-08-04; results re-run pending
---

## Why

An approximate automorphism of a **disconnected** graph is not the quantity the
paper measures. Isolated nodes are interchangeable with each other at zero
structural cost, so a disconnected graph hands the search free symmetry that
says nothing about the structure being probed. Dominik's call, 2026-08-04:
"it makes no sense to search for symmetries on disconnected graphs."

## What was wrong

**8.5% of the V2 test set and 8.3% of the training set were disconnected** —
246 graphs. Not a code defect: both generators were behaving correctly and two
threshold effects did the work.

| Cell | Rate | Mechanism |
|---|---|---|
| `ER_nNodes20_density15` | 65/100 | ER at n=20, d=0.15 sits essentially **on** the connectivity threshold `ln(20)/20 = 0.1498`. Isolated nodes are the expected behaviour. |
| `LRM_ER_nNodes50_density15_rew*` | 37–47/100 | LRM builds its base on `n/2 = 25` nodes, so this is ER(25, 0.15) against `ln(25)/25 = 0.129` — barely above threshold. Profile `[48,1,1]`. |
| `LRM_ER_nNodes50_density40_rew*` | 1/100 | LRM adds each lateral edge w.p. 0.15 over `n/2` pairs; `0.85^25 = 1.7%` of the time it adds none and the halves never join. Profile `[25,25]`. |

BA is connected by construction (`m >= 1`) and was never affected.

**This is a change against the published results, not a V2 regression.** The V1
test set was swept from git `HEAD` and carries the same population:
**81 of 1092 graphs disconnected, 7.4%**, in the same cells, from the same two
mechanisms. The V1 numbers in `results/combined_results.csv` were computed over
it.

## It costs the LRM nothing

Worth stating explicitly because the intuition runs the other way. The half-swap
`sigma(i) = i + n/2` is an **automorphism of every LRM**, connected or not, with
lateral edges or without: a lateral edge `(i, i+n/2)` maps onto itself, and each
half maps onto its mirror. Verified directly — under the half-swap, **S' = 0.0
for all 200 rew0 test graphs**, with lateral-edge counts from 1 to 9.

So the perfect rew0 symmetry the model is built around survives the filter
untouched. What the filter removes is only the free symmetry of isolated nodes.
Note also that of the 37 disconnected `rew0 d15` graphs, *all* had lateral edges
— their disconnection was isolated nodes inside a half, not a missing bridge.

## What changed

`scripts/generate_graphs.py` v3 -> **v4**. `sample_connected()` rejection-samples
until `nx.is_connected(G)`, tested on the **final** graph (rewiring removes an
edge and adds a non-edge, so it can disconnect a connected base).

Seeding is **minimal churn**: `derive_seed(..., attempt)` appends `|a{attempt}`
only for `attempt > 0`, so attempt 0 hashes exactly the v3 key. Every graph that
already passed keeps its bytes and its manifest hash.

```
training:  7 of   84 redrawn (8.3%) —  5 of 28 cell files changed hash
test:    239 of 2800 redrawn (8.5%) — 11 of 28 cell files changed hash
disconnected graphs remaining: 0     (both splits, verify: OK)
```

`scripts/generate_training_data.py` (the V1 generator: no filter, no derived
seeds, no manifest) now refuses to run and points at `generate_graphs.py`.

Related, found on the way and fixed separately: the eigenvector-centrality
fallback in every guided arm was *narrower* than the exception it caught —
`eigenvector_centrality_numpy` raises `AmbiguousSolution` on any disconnected
graph — which killed 2 workers per guided production run. Now
`src/utils/centrality.py::eigenvector_centrality_safe`, solving per connected
component. Kept even though the generator no longer emits disconnected graphs:
`guidance_matrices` is reachable from ad-hoc analyses and from `data/test_large`.

## Blast radius

- **All hyperparameter searches invalidated.** The training objective is a mean
  over 84 graphs and 7 of them moved. The 7 running searches (`qsa_centrality`,
  `basin`, `basin_centrality`, `pso`, `pso_centrality`, `de`, `de_centrality`)
  were killed at ~16h rather than at completion, sinking 16h instead of 60–180h.
  Journals under `runs/optuna/` are stale and must not be resumed — a fresh
  study name or a cleared journal per method.
- **952 per-graph test results quarantined**, not deleted, to
  `solutions_v2_stale_pre_connectivity/` — 239 changed graphs x 4 completed
  methods, minus the 4 that never existed because of the centrality crash. Plus
  44 combined pickles / timing CSVs, which aggregate a whole cell and so go
  stale as soon as one of its graphs does.
- The 17 test cell files that did not change need **no** re-run.

## For the manuscript

- **Data section (with text-07):** state that both splits are conditioned on
  connectivity and why — an approximate automorphism of a disconnected graph is
  not the target quantity. Give the mechanism, not just the rule: ER n=20 d=0.15
  sits on `ln(n)/n`, and the LRM's density parameter applies to its `n/2`-node
  base, which is the same threshold argument one size down. This doubles as the
  place to make the base-vs-whole-graph density convention explicit.
- Note that BA needs no conditioning (`m >= 1`), so the filter binds only on ER
  and on LRM's ER base.
- **repro-01:** `manifest.json` now records `connected_only: true`,
  `generator_version: 4` and a per-cell `redrawn_for_connectivity` count;
  `--verify` regenerates and checks every hash.

## For the reviewer letter

- Disclose it as a **change of the evaluation data against V1**, unprompted by
  any reviewer. The honest framing: the V1 test set was ~7.4% disconnected, the
  V2 numbers are computed on a fully connected set, so V1 and V2 figures are not
  drawn from the same population and the revision's numbers supersede rather
  than merely refine the submitted ones.
- Pre-empt the obvious objection about the LRM: conditioning on connectivity
  does **not** weaken the family's designed symmetry. Give the one-line proof
  (the half-swap maps every lateral edge onto itself) and the verification
  (S' = 0 under the half-swap on all 200 rew0 graphs).
- Ties into text-07 (data description) and repro-01 (reproducibility package):
  the split is now regenerable and hash-verifiable from one command, which is
  the concrete answer to "what data did you use".
