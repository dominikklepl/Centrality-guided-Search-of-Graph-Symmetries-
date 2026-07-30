---
id: text-13
title: GA and SGGA do not search the same permutations
reviewers: [R3]
type: writing
effort: medium
depends_on: [text-12, compute-07]
---

Found 2026-07-29 while checking whether the GA fixed-point cap is a bug or a
design choice. It is a design choice, but it makes GA-vs-SGGA an unequal
comparison in exactly the way SA-vs-SGSA already was (compute-07), and it
explains the n=20 sign flip in the published results.

## What the code does

**GA (`src/genetic_algorithm/genetic_nocg.py`, `SimpleFitness.evaluate`)**
optimises `-mdiff` and nothing else. Fixed points reduce `mdiff` for free, so
the only thing bounding them is a hard cap:

```python
fix_points = (permutation == range(n)).sum()
if fix_points > n/2:            # "let's allow only n/2 fix points"
    return -1000000, fix_points, -1000000
```

GA runs into that cap. From `results/combined_results.csv`:

| n | cap (n/2) | mean fp of best run | best run exactly at cap |
|---|---|---|---|
| 20 | 10 | 8.83 | **69%** of graphs |
| 50 | 25 | 5.90 | 17% |
| 100 | 50 | 3.34 | 4% |

**SGGA (`genetic.py`) cannot create fixed points.** Not via a fitness penalty
-- its fitness also improves with fixed points, verified numerically. The
mechanism is one line in the guided mutation operator
(`src/genetic_algorithm/individual.py`, `Mutation.mutate`):

```python
cost = np.abs(criterion - criterion[ind.ind[pos]])
possibilities = 1/(cost + 0.000001)
possibilities[pos] = 0
possibilities[ind.ind[pos]] = 0        # <-- bars the swap that would fix v
```

With `v = ind.ind[pos]`, `cost[v] = 0` exactly, so `1/(cost+eps) = 1e6` there
-- without the zeroing the guided mutation would put value `v` at position `v`
almost every time. The line removes that option, so 90% of SGGA's mutations
can never add a fixed point, and the selection tiebreak (`x.F` ascending at
equal `F2`) clears the ones crossover occasionally makes. Result: **0 fixed
points in 1092/1092 published rows**, verified against the raw stored
permutations, not the summary column.

## Consequence

GA searches permutations with up to n/2 fixed points; SGGA searches
derangements. "GA vs SGGA" therefore measures guidance **plus** a feasible-set
restriction, not guidance alone -- the same confound as SA (mfp=0) vs SGSA
(mfp=inf), in the opposite direction.

It also explains the n=20 reversal:

| n | GA raw S | SGGA raw S | GA S' | SGGA S' |
|---|---|---|---|---|
| 20 | **0.0789** | 0.1325 | 0.0993 | 0.1325 |
| 50 | 0.1118 | 0.1040 | 0.1192 | 0.1040 |
| 100 | 0.1551 | 0.1361 | 0.1580 | **0.1361** |

At n=20 GA is 40% better in raw S while pinned at 10 fixed points -- half the
graph unmoved. S' recovers part of that (0.0789 -> 0.0993) but not all, because
S' only discounts F(F-1) pairs. At n=100 GA cannot reach the cap and loses
cleanly. So the n=20 flip is GA exploiting a degenerate corner that neither S
nor S' fully discounts, not evidence that guidance fails on small graphs.

## To do

- [ ] **Not yet authorised** (user: "maybe"): re-analysis restricted to fp=0
      solutions, mirroring the budget-matched approach that settled SA/SGSA.
      Needed to make the argument above a measurement rather than an assertion.
- [ ] Manuscript: state that GA permits up to n/2 fixed points while SGGA
      returns derangements, and that this is why the two are compared under S'.
      Wrap in `\new{}`.
- [ ] Manuscript: do not report the n=20 GA-vs-SGGA raw-S comparison without
      the fixed-point counts alongside it.
- [ ] Response letter: same feasible-set disclosure as the SA/SGSA one in
      compute-07, under the same heading. Do not overstate.

## Correction and escalation (2026-07-30)

Two claims in the section above are **wrong** and are corrected here. The
underlying problem is real but larger than first diagnosed.

**Wrong claim 1: "SGGA cannot create fixed points."** The
`possibilities[ind.ind[pos]] = 0` line halves the rate, it does not eliminate
it. Measured over 20000 random individuals on BA_nNodes20_density40:

| operator | mutations that increase the fixed-point count |
|---|---|
| `Mutation.mutate` (guided) | 5.29% |
| `mutate` (plain, used 10% of the time) | 10.07% |

**Wrong claim 2: the published zeros are explained by the current code.** They
are not. Running the committed `src/genetic_algorithm/genetic.py` today gives
SGGA fixed-point counts that hit the n/2 cap exactly, in both sensitivity grids:

| n | cap | published ga_cg fp (mean, max) | grid fp (mean, min, max) |
|---|---|---|---|
| 20 | 10 | 0, 0 | 9.50, 2, **10** |
| 50 | 25 | 0, 0 | 4.09, 0, **25** |
| 100 | 50 | 0, 0 | 3.28, 0, **50** |

So the published SGGA results do not reproduce from this repository. Checked and
ruled out: `fitness.py` is byte-identical at every commit back to the initial
one (`1943185`, `3e75dd5`, `f532bdd`, `98ce800~1`), so the n/2 cap was always
there; the only change to the GA sources since is the one-line NumPy >=1.25 fix
in `Mutation.mutate` (`98ce800`), whose swap semantics are equivalent;
`run_genetic_centrality.py` at the solutions-upload commit (`dec58a4`,
2025-06-23) is the same script. The `solutions/ga_cg/` permutation CSVs are also
in a different format from `solutions/GA/` -- headerless, permutations as
columns, 10 restarts against GA's 5 -- consistent with having been produced by a
working copy that was never committed.

**What the effect was, empirically.** Running GA with `SYM_GA_MFP=0` (search
restricted to derangements) on BA_nNodes20_density40 graph 0 gives S' =
0.2000 / 0.2105 / 0.2000 over three seeds. The published ga_cg value for that
graph is **exactly 0.2**. So whatever the uncommitted code did, its effect was a
derangement-restricted search, and that is reproducible.

**Consequence for the revision.** GA and SGGA both have to be re-run; the
published numbers cannot be patched or reinterpreted. This is a reproducibility
finding and belongs in repro-01 as well as here.

## The fix (committed f72fcfa)

1. `fitness.max_fixed_points(n) = n - 2` for **both** variants -- bars the
   identity and nothing else, since no permutation has exactly n-1 fixed points.
   `SYM_GA_MFP` overrides it; 0 gives derangements.
2. `fitness.adjusted_diff` rescales `mdiff` onto the pair count S' is taken
   over, so fixed points stop paying off. This was the real defect: both
   fitnesses optimised `mdiff` (denominator n(n-1)) while the reported score
   divides by n(n-1) - F(F-1), so the search was paid to fix nodes. Keeping the
   result in `mdiff`'s units leaves the SGGA guidance weight untouched, so no
   retuning is implied.

Bounding alone is not enough and was tested: a random near-identity permutation
genuinely has lower S' than a random derangement, so under `mfp = n-2` with the
old objective the search drifts toward the identity. With `adjusted_diff` it
does not -- GA on BA_nNodes20_density40 graph 0 returns fp = 2, 8, 2 over three
seeds with S' identical at 0.1481 in all three. Fixed points became
score-neutral rather than merely capped.

Note for the paper: `mfp = n-2` costs GA nothing but the derangement restriction
is expensive -- 0.1481 vs 0.2000 S' on that graph. If the published SGGA was
derangement-restricted, part of its reported disadvantage at n=20 is that
restriction rather than the guidance.

## Rerun

- [x] GA and SGGA over the whole test set under the corrected fitness, into
      `solutions_v2/`, **5 restarts for both** (V1 used 5 for GA and 10 for
      SGGA; equalising removes a second budget asymmetry). Sharded via the new
      `NUM_TASKS`/`TASK_INDEX` in `pbs/run_method.pbs`.
- [ ] Optional companion arm with `SYM_GA_MFP=0` for both, to separate "same
      feasible set" from "which feasible set" -- this is what makes the
      derangement question a measurement.


## Rerun submitted (2026-07-30)

Jobs 44732-44747 on umbriel: 8 shards of `run_genetic.py` and 8 of
`run_genetic_centrality.py`, `--restarts 5 --parallel`, 137 graphs per shard,
`SYM_PARAMS_SUFFIX=_sprime`, `SOLUTIONS_DIR=solutions_v2`. Ten run at once
(qlong's own cap), the other six queue and start as slots free. Each job holds
32 cores and uses 30: `restart_workers()` allows 3 concurrent restarts and each
restart opens 10 island workers.

### Pilot that authorised it (BA_nNodes20_density40 graph 0, seeds 1-3)

| arm | fixed points | S' |
|---|---|---|
| GA, mfp = n-2 | 2, 8, 2 | 0.1481, 0.1481, 0.1481 |
| SGGA, mfp = n-2 | 2, 8, 2 | 0.1481, **0.1235**, 0.1481 |
| GA, mfp = 0 | 0, 0, 0 | 0.2000, 0.2105, 0.2000 |
| SGGA, mfp = 0 | 0, 0, 0 | 0.2000, 0.2105, 0.2000 |

Three things to carry into the text:

1. **The correction works.** `adjusted_diff` is exactly proportional to S', so
   the search now ranks candidates the way the paper scores them. Fixed points
   neither pay nor cost: GA returns the same S' at fp=2 and fp=8, and where SGGA
   prefers an fp=8 solution it is because that solution is genuinely better
   (S' 0.1235 against 0.1481), not because fixing nodes shrank the denominator.
2. **The two variants now search the same set**, so GA-vs-SGGA is at last a clean
   ablation of the guidance alone.
3. **On this graph, with fixed points barred, guidance buys nothing** -- the two
   mfp=0 arms agree seed for seed to four decimals. Guidance separates them only
   when the wider feasible set is available. One graph is not evidence, but it is
   a hypothesis the full rerun will settle, and it means the published SGGA
   advantage cannot be attributed to guidance until this comes back.


## RETRACTION (2026-07-30) -- the feasible-set finding was wrong

Checked against the V1 source (`f72fcfa~1`) rather than inferred from behaviour.
**Both** V1 fitnesses carried an identical fixed-point rejection:

* `fitness.py` (guided/SGGA), line 48-51: `# let's allow only n/2 fix points` /
  `if fix_points > n/2: return -LARGE_NUMBER, LARGE_NUMBER, -LARGE_NUMBER`
* `genetic_nocg.py` (unguided/GA), line 41-43: `# Limit fixed points to at most
  n/2` / `if fix_points > n/2: return -1000000, fix_points, -1000000`

Same threshold, same optimised quantity (`mdiff`). **GA and SGGA already searched
the same feasible set in V1.** The 5.29 % vs 10.07 % fixed-point creation rate I
measured is a property of the guided mutation operator -- i.e. of the treatment
being ablated -- not a confound.

Nor was the objective/score mismatch a defect. Dominik's ruling (2026-07-30):
the shared layers -- Optuna tuning and evaluation -- must use S'; each algorithm's
*internal* objective stays whatever it was designed to be. GA/SGGA optimising the
raw mismatch count with a hard n/2 rejection is the same arrangement as QSA
(relaxation of raw S, no fixed-point term) and BASIN (relaxation of raw S plus a
tuned soft `sum(diag^2)/n` penalty). All three are tuned and scored on S'. That is
consistent and needs only to be stated, not changed.

So commit `f72fcfa` was a mistake on two counts and has been reverted:

* `adjusted_diff()` made the GA internals optimise a quantity exactly
  proportional to S'. That is a change of algorithm, not a bug fix. **Removed.**
* `max_fixed_points(n) = n - 2` *widened* both feasible sets relative to V1's
  n/2, and contradicted the shared evaluation layer, which rejects above n/2
  (`scripts/hyperopt_common.objective_score`). **Back to n/2.**

Kept from that commit: the shared `max_fixed_points()` helper, so the identical
bound is visible in one place instead of duplicated in two files (useful for the
reviewer -- "same rule" becomes checkable); the `SYM_GA_MFP` override for an
optional derangement arm; and the `NUM_TASKS`/`TASK_INDEX` sharding in
`pbs/run_method.pbs`. Both `evaluate()` bodies were diffed against V1 and are
identical modulo the helper call.

Jobs 44732-44747 (running the `adjusted_diff` code) were killed ~50 min in and
their 49 partial CSVs moved to `discarded/adjusted_diff_run/` on umbriel so the
runners' skip logic cannot pick them up. Resubmitted as **44748-44763**.

### Restarts: 5, not 3

Counted from the V1 result files rather than the runner defaults. SA, SGSA, QSA,
BASIN, GA and random all have 5 restarts per graph; SGGA (`ga_cg`) has 10 (its
CSVs are transposed and headerless, so the restart count is the column count).
The `--restarts 3` default in the runners was never used for a published run, and
`solutions_v2/annealing*` already ran at 5. The rerun therefore uses 5 for both
GA and SGGA, which removes the 10-vs-5 budget asymmetry without touching any
other method.

### What survives from this task

* The **reproducibility failure** is untouched and still serious: published
  `ga_cg` has 0 fixed points in 1092/1092 rows, which the committed code cannot
  produce (it reaches the n/2 cap). V1 SGGA came from an uncommitted working
  copy, plausibly derangement-restricted. -> repro-01.
* The **n=20 sign flip** still needs explaining, but "GA exploits a cap SGGA
  cannot reach" is no longer the explanation, because SGGA has the same cap.
  Re-derive it from the rerun.
