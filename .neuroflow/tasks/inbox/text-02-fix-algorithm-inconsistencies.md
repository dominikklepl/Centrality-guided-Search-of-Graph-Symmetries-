---
id: text-02
title: Resolve inconsistencies in the algorithm descriptions
reviewers: [R2.2]
type: writing
effort: medium
priority: high
status: items 1-2 verified 2026-07-29, decision made; items 3-4 outstanding
---

## 1. GA sign — VERIFIED: code correct, manuscript wrong

R2.2 is right that the printed objective is wrong, and it is a text error only.

Manuscript (`REVISION/approx_sym_ga_ann.tex:382`):

> The composite fitness value is then defined as $f(P)=\mathcal{S}(A,P)-10\,C(P)$,
> which is minimised by the algorithm.

Code (`src/genetic_algorithm/fitness.py:67-71`) returns

```python
- mdiff / n*(n-1)/2  - 10*same_vertices
```

and this is **maximised**, not minimised — `individual.py:166` selects on
`ind.fitness > best_f`, and `population.py:88,104` sort with `reverse=True`.
Maximising `-X - 10C` is minimising `X + 10C`, so centrality mismatch is
**penalised**, exactly as the stated purpose of similarity guidance requires.

**Fix:** write $f(P)=\mathcal{S}(A,P)+10\,C(P)$, minimised.

Everything else in the fitness definition checks out against the code:
- $C(P)$ denominator $n/(3(n-F_{\mathrm{fp}}(P)))$ matches `n*(...)/(3*bitmap.sum())`
- the sum runs over non-fixed vertices only — matches the `bitmap` indexing
- the three centralities match: degree (`self.vertices`), betweenness
  (`centralities2`), Bonacich (`centralities`)
- tournament tie-breaks in the text match `individual.py:171-178`
- the $n/2$ fixed-point cutoff matches `fitness.py:50`

## 1b. A second discrepancy the reviewers did NOT catch

The first term of the coded fitness is **not** $\mathcal{S}(A,P)$. Python operator
precedence makes

```python
mdiff / n*(n-1)/2      # == mdiff*(n-1)/(2n)
```

whereas $\mathcal{S}(A,P) = \|A-PAP^\top\|_1 / (n(n-1))$ (Eq. eq:s_value) needs
`mdiff / (n*(n-1))`. Missing brackets. The coded term exceeds $\mathcal{S}$ by exactly
$(n-1)^2/2$ — verified numerically at 180.5, 1200.5, 4900.5 for n = 20, 50, 100.

Only the *ratio* of the two terms matters for search, so the effect is that similarity
guidance is weighted far more weakly than the nominal factor of 10. Measured share of
the objective contributed by the centrality term, 200 random permutations per graph:

| Graph | n | as coded | if $\mathcal{S}$ were used literally |
|---|---|---|---|
| BA d15 | 20 | 22.8 % | 98.2 % |
| BA d15 | 50 | 6.4 % | 98.8 % |
| BA d15 | 100 | 2.6 % | 99.2 % |
| ER d40 | 100 | 0.8 % | 97.6 % |

Consequences to state in the revision:

1. Guidance strength implicitly decays as $1/(n-1)^2$. This is a candidate mechanism for
   R3's observation that SGGA beats BASIN at small n and weakens as n grows.
2. Implementing the printed formula literally would give the centrality term ~98 % of the
   objective, so the GA would largely ignore adjacency mismatch. The behaviour as coded
   is the more sensible algorithm.

**Results are not affected.** The reported score is computed independently of the
fitness, in `run_genetic_centrality.py:70`:
`value = np.linalg.norm(A - PAP, ord="fro")**2 / (N*(N-1))`, which equals
$\mathcal{S}(A,P)$ for a 0/1 adjacency matrix (entries of $A-PAP^\top$ lie in
$\{0,\pm1\}$, so $|x| = x^2$). Worth stating in the manuscript. The precedence slip
changes only the search trajectory, not the reported metric.

### DECISION (Dominik, 2026-07-29): option (a) — document as implemented

Do **not** change the code. Write the objective the GA actually optimises:

$$f(P) = \frac{\|A-PAP^\top\|_1\,(n-1)}{2n} + 10\,C(P)$$

equivalently $f(P) = \tfrac{(n-1)^2}{2}\mathcal{S}(A,P) + 10\,C(P)$, i.e. an effective
guidance weight of $20/(n-1)^2$ in $\mathcal{S}$ units. Report that weight explicitly and
use the $1/(n-1)^2$ decay in the discussion of the size-dependent SGGA advantage.
Rationale: no re-run, honest about what produced the results, and it converts a latent
inconsistency into an explanation of an observed effect.

## 2. $D(P)$ is undefined — traced

Sec 3.4 (`:390`) refers to "lowest $D(P)$" and termination at $D(P)=0$, undefined.
`genetic.py:108` sorts the global best on `x.F2`, and `F2 = -mdiff`, so $D(P)$ is the
**unnormalised** mismatch $\|A-PAP^\top\|_1$. Define it, or reuse existing notation.

Related mislabelling: `:369-370` calls $\mathcal{S}(A,P)$ "the normalised symmetry score",
`:382` calls it "the unnormalised symmetry score". In the code these are two distinct
quantities — the (mis-)normalised term inside the fitness, and the raw `mdiff` retained as
`F2`. They need distinct symbols.

## 3. BASIN row-normalisation — outstanding

R2.2: row-normalising S and T after each update makes the Frobenius-norm penalty
effectively constant if all rows keep unit norm. Check `src/basin/opt.py` against `:403`
("constrained to have unit $\ell_2$ norm row-wise") and $\mathcal{L}_{\mathrm{L2}}$ at
`:427`. Overlaps compute-03: if the penalty is inert the ablation will show it, and that
must be reported.

## 4. Greedy row-wise projection — outstanding

R2.2: independent row maxima need not form a valid permutation. Tuned
`eval_mode="hungarian"` in `hyperparameters/basin_hyperopt/best_params.pkl` suggests
Hungarian assignment was actually used. Verify which projection produced the submitted
results and correct the text.
