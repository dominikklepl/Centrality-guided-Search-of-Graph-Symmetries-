---
id: compute-09
title: BASIN returned degenerate permutations; four causes, all fixed
reviewers: [R1.2, R2.3]
type: experiment
effort: medium
blocks: [analysis-01, compute-01, compute-03, text-08]
status: fixed, verified locally, retune running 2026-07-30
---

## Symptom (Dominik's concern, 2026-07-30)

> "the reduced fixed-point penalty in BASIN is leading to solutions with way too
> many fixed points (so effectively getting worse solutions than before)"

Confirmed, and worse than suspected. Measured over the 115 finished V2 BASIN
graphs (575 restarts) under `hyperparameters/basin_hyperopt_sprime`:

| n | restarts | mean F | frac F > n/2 | frac F == n |
|---|---|---|---|---|
| 50 | 390 | 0.50 | 0.000 | 0.0000 |
| 100 | 185 | 8.00 | 0.076 | 0.0486 |

Nine restarts returned the **exact identity permutation**, for which S' is
undefined. Concentrated in ER n=100 density 40, graph indices 11, 30 and 36 --
there *every* restart collapsed.

## Four independent causes

1. **The denominator in `_compute_loss` was wrong and unclamped.** It read
   `n(n-1) - 2 F(F-1)`; the spurious factor 2 makes it negative once
   F > ~0.71 n, which at n=100 is reachable. Past that point the symmetry loss
   *flips sign* and is unbounded below, so gradient descent is actively rewarded
   for adding fixed points. Now `torch.clamp(n(n-1) - F(F-1), min=4n-6)`; the
   floor is exact, since no permutation has exactly n-1 fixed points, so barring
   the identity gives F <= n-2 and hence the denominator >= 4n-6 > 0.

2. **The fixed-point penalty was bounded above by its own weight.** It was
   `fpw * sum(diag^2) / n <= fpw`. The tuned `fpw` is 0.2205 while a genuine
   solution pays ~0.32 in symmetry loss, so the identity was the *true global
   minimiser* of the loss -- not a search failure. And the search range starts at
   0.01, so most of the space has this property. Replaced with a barrier that
   diverges as the diagonal fills:
   `fpw * f / clamp(1 - f, min=1/n)` with `f = sum(diag^2)/n`.

3. **Three selection steps ranked candidates by S, which the identity
   minimises.** `evaluate`, `multi_restart` and the runner's `argmin`. So even
   when a good restart existed it could be thrown away: at ER n=100 d40 graph 11
   the old code had a restart at S' = 0.2741 and reported the identity instead.
   All now rank by S' (`BASIN.score` returns both, and returns `inf` for
   F > n/2). The runner's outer `argmin` was fixed separately in `collect_results`
   (compute-08 point 5).

4. **Fixed points are produced by the rounding, not by the descent.** At the
   tuned `beta` = 5.10 the softmax is near-uniform, so the *soft* diagonal the
   penalty sees is ~0 while the *rounded* permutation has F ~ 70. No weight on a
   soft penalty can prevent that. `evaluate` now also computes Hungarian
   assignment with the diagonal forbidden, guaranteeing an F = 0 candidate always
   exists, and picks the best of the three roundings under S'. It is a candidate,
   not a constraint, so genuine fixed points remain available when they win.

Also removed: `eval_mode`, which was a constructor argument `evaluate` never
read -- it always computed both roundings. It described a choice the code did not
make. Restored to the search: `m_is_ratio`, pinned to `[False]` in V1, which is
why the tuned configuration used m = 4910 at n = 20 as well as at n = 100.

Fix in `9ed6b6f`.

## Verification: does the fix make BASIN worse where it was not broken?

A/B harness holds hyperparameters, graphs and restart seeds fixed and swaps only
`src/basin/opt.py` (submitted version from `9ed6b6f~1` vs corrected). Both sides
scored by the *same* external function, so neither benefits from its own notion
of "best". Params: `basin_hyperopt_sprime`. 3 restarts, `max_iter` 2000.

| set | graphs | mean delta S' (new vs old) | new better |
|---|---|---|---|
| n=20 training | 4 | +0.00 % (bit-identical) | 0/4 |
| n=50 training | 12 | -0.43 % | 4/12 |
| n=100 training | 12 | -0.41 % | 5/12 |

Per-graph deltas are within +-3 % in both directions, i.e. run-to-run noise, and
the mean leans slightly to the corrected code. Wall-clock is unchanged (6.4 s vs
6.5 s per graph at n=100, 3 restarts), so the extra rounding candidate costs
nothing measurable.

On the collapsed cases, reproduced exactly with production seeding (`42 + idx`,
5 restarts):

| graph | submitted code | corrected code |
|---|---|---|
| ER n100 d40 [11] | F = 98,98,98,100,98 -> reports F=100, S' = inf | F = 0 x5, S' = 0.3661 |
| ER n100 d40 [30] | F = 100 x5, S' = inf | F = 0 x5, S' = 0.3766 |
| ER n100 d40 [36] | F = 100 x5, S' = inf | F = 0 x5, S' = 0.3394 |

Tuning objective over all 60 training graphs (1 restart, metric S', the tuner's
own protocol): submitted **0.102735**, corrected **0.102718**. Identical to four
significant figures, and **zero rejections on either side**.

That last number is the explanation for how this survived tuning: *no training
graph collapses at 1 restart*, so the search never saw the failure and had no
gradient against it. The failure needs test graphs at 5 restarts. Worth stating
in the response letter as a limitation of tuning on a held-out-by-size training
set.

## The honest trade

At BA n=100 d40 the degenerate F = 70 solution scores S' = 0.2886 while the
derangement scores 0.2966. Under *pure* S' the degenerate solution genuinely
wins, so rejecting F > n/2 costs about 3 % there. Taken anyway, because every
other method in the comparison applies the same bound (`hyperopt_common`, the GA
family, `run_random.py`), and because reporting a score whose denominator is
about to go negative is not a result. State this explicitly rather than hiding
it -- it is a property of S', not of BASIN.

## Tune/run mismatches found while checking, all closed

| | search (submitted) | production (submitted) |
|---|---|---|
| F > n/2 rejection | applied | none |
| `max_iter` | 1000 | 2000 |
| `eval_mode` | argmax | hungarian (both dead) |
| restarts | 1 | 5 |

`max_iter` in `scripts/hyperopt_basin.py` is now 2000, matching production. The
configuration was previously selected under half the descent budget it was
deployed with -- and the second 1000 iterations are exactly where the collapse
develops.

## Consequences

- BASIN production arm quarantined on umbriel as
  `discarded/basin_precollapse/basin`; the superseded tuning artefacts as
  `hyperparameters/superseded/basin_hyperopt_sprime_precollapse` and
  `runs/optuna/superseded/basin_sprime_precollapse.journal`.
- S' retune with the corrected code and the full penalty search: umbriel job
  **44770** (qprodu, 32 cores, 24 h, 500 trials). A 3-worker 40-trial local run
  is going in parallel as a sanity check on the search space.
- BASIN production rerun waits on 44770.
- compute-03 (BASIN ablation) must be redone against the corrected code; note
  the V1 pickle carries `constrain_ortho: False`, so the published BASIN never
  applied the orthogonality penalty the manuscript describes.

## Manuscript

All in `\new{}`:

- the corrected loss denominator, including the `4n-6 > 0` argument;
- the divergent fixed-point barrier replacing the bounded penalty;
- the three-way rounding and that selection is on S', not S;
- that all penalty weights are now tuned, as Sec 5.3 already claimed;
- the F <= n/2 feasibility bound, now shared with every other method (text-08
  reconciles `n/2` vs `N-2` vs `N//2` across the methods).
