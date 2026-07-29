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
