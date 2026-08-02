# Selection protocol for the V2 hyperparameter searches

Adopted 2026-08-02. This document fixes, in advance and in one place, how a
configuration is chosen for every reported method. It exists because the
previous protocol selected the two tabu arms by *different* rules -- TS by a
violation-first salvage, SGTS by score-among-feasible -- which made the guided /
unguided ablation a comparison of selection rules rather than of algorithms.

Everything here is decided before the searches run. Nothing in it is a
post-hoc choice made after seeing results.

## 1. The degeneracy this exists to prevent

With `B = A` the identity is a global optimum of the unnormalised mismatch
`D = ||A - PAP^T||_F^2`, and `S' = D / (n(n-1) - F(F-1))` softens the degeneracy
without removing it: a near-identity almost commutes with `A`, so `D` itself
falls. On training graph 17 (n=50) a tabu configuration reached `F = 48` with
`D` collapsing into the region where `S' = 0.0206` against `0.1795` for a
genuine solution on the same graph. **Neither `S` nor `S'` diagnoses this. Only
`F` does.**

The training and test corpora are BA, ER and LRM graphs, which are asymmetric
almost surely. A permutation fixing more than half the nodes of such a graph is
therefore near-certainly the degeneracy rather than a genuine automorphism.
That is the justification for the threshold, and it is a property of the
corpus, not of any method.

**Definition.** A solution is *degenerate* when `F > n/2` **and** `D > 0`.

The `D = 0` exemption is required, not defensive. The pre-flight of §7 found
that **6 of the 60 training graphs carry twin nodes** -- two nodes with the same
neighbourhood -- whose transposition is an *exact* automorphism with `D = 0`,
`S' = 0` and `F = n - 2` (graphs 6, 7, 8, 24 at n=20; 49, 52 at n=50; all BA,
where degree-1 leaves share a hub). A bare `F > n/2` rule rejects the perfect
solution on those graphs, condemning the corpus rather than the method.

The exemption cannot be exploited: to escape the criterion a method must produce
an exact automorphism, which is the global optimum and precisely the answer
being sought. `D` is exactly zero or bounded away from it -- for binary `A` the
entries of `A - PAP^T` are integers -- so no tolerance is involved. The
degeneracy never reaches it: the collapsed tabu solution on training graph 17
sat at `D = 8.0` with `F = 48` of `50`, and remains rejected.

## 2. What each method returns (inner selection)

Every method runs four independent restarts per graph. A method returns

> the lowest-`S'` restart among the non-degenerate ones,
> falling back to the lowest-`S'` restart overall when all four are degenerate.

This replaces plain best-of-four by `S'`, which was actively harmful: a
degenerate solution has a spuriously *low* `S'`, so best-of-four preferentially
returned the collapsed restart, and adding restarts made collapse more likely
rather than less.

**This applies identically in tuning and in evaluation.** It is part of the
definition of the method, not a tuning-time filter, and the Methods section
states it as such. It does not alter any reported number: the reported `S'` is
the honest `S'` of whatever the method returns, and a method that can only
produce degenerate solutions still reports as such (§5).

This is deliberately distinct from the earlier `REJECT_SCORE` treatment, which
*replaced* the score of a degenerate solution with 1000 and is search-only. The
rule here never touches a score; it chooses between solutions the method itself
produced.

**Partial exception: QSA.** Frank-Wolfe from the barycenter is deterministic, so
its four restarts would return the identical answer and the run collapses to one;
there is nothing to select between and no budget advantage in pretending
otherwise. But `init_method` is a *tuned categorical*, and the random
initialisations do run four genuine restarts. Those are selected by the rule
above like every other method. The implementation
(`scripts/hyperopt_qsa.py`) tests `violation > 0` rather than calling
`restart_key`, which is the same predicate: `collapse_violation` is positive
exactly when `F > n/2` and `D > 0`.

**Why this also settles seed robustness.** The four restarts already are four
independent random draws -- in `robust_tabu` they differ in start derangement
and tenure draws from one shared generator; in SGTS they are one per centrality
with seeds `seed + i`. The seed sensitivity that motivated an extra confirmation
stage (the same TS configuration measuring violation 0.0267 during tuning and
0.0093 on audit) was *caused by* best-of-four picking whichever restart happened
to collapse -- a coin flip per graph. Feasible-preferring selection removes that
coin flip rather than measuring it: the returned solution is degenerate only
when all four restarts are, which is both far rarer and far more stable. No
repeat stage, no extra compute, no reduction in the trial budget.

Restart seeds are `42 + graph_index`, identical for every trial, so trials are
compared on identical randomness.

## 3. What the search optimises (trial objective and constraint)

For each training graph `g`, with `P_g` the solution the method returned under §2:

```
v_g   = 0                     if D_g == 0    exact automorphism, always feasible
      = max(0, (F_g - n_g/2) / n_g)  otherwise    scaled by n so sizes compare
value = aggregate_g S'(A_g, P_g)             graph weighting: one vote per graph
constraints = ( max_g v_g ,  mean_g v_g )    feasible iff both <= 0
```

`value` is the honest `S'` even for a degenerate solution. Suppressing it would
restore the cliff in the response surface that the constraint formulation exists
to remove.

**Why a pair, and why `max` first.** The previous protocol used the mean alone,
and a mean over sixty graphs cannot see single-graph catastrophic collapse:
`F = 48` of `50` on one graph contributes `0.46/60 = 0.0077`, comfortably under
the `0.02` tolerance then in force. That blind spot is what let a collapsing TS
configuration be selected as feasible. `max_g v_g` is zero exactly when no
graph collapsed, which is the criterion we actually mean. `mean_g v_g` is zero
whenever the max is, so it never binds independently -- it exists only to order
*infeasible* trials by how widespread the collapse is, which is the gradient the
sampler needs and the max alone does not provide.

**No tolerance.** `COLLAPSE_TOL` is removed. Feasible means no training graph
collapsed, full stop. The tolerance existed to admit configurations under the
mean statistic, and it is exactly the mechanism that admitted the collapsed one.

**Pruning.** Batches accumulate, so the constraint is recomputed over every
graph seen so far and recorded after each batch. A pruned trial therefore
carries a genuine lower bound on its max violation rather than none at all. It
remains a lower bound -- a trial pruned after 30 of 60 graphs may collapse on a
graph it never saw -- which is an accepted residual and is stated as a
limitation.

## 4. Adoption

The adopted configuration is the constraint-aware best trial: **the lowest
`value` among trials with `max_g v_g = 0`.** Ties break on the lowest trial
number. This is Optuna's own constraint-aware selection and requires no
post-hoc step.

## 5. Salvage, when no trial is feasible

A method that cannot find any configuration staying out of the collapse regime
is a reportable result, not an error. In that case adopt lexicographically on

1. number of training graphs whose returned solution is degenerate,
2. `max_g v_g`,
3. `value`,
4. lowest trial number.

and **report the method in every results table as having failed the feasibility
criterion**, with its collapse statistics beside its scores. The score of such a
method is not comparable to a feasible method's and the tables must say so.

## 6. Reporting

Every results table -- training and test -- carries mean `F` and the count of
graphs with `F > n/2` alongside `S'`. This is the only quantity that diagnoses
the degeneracy, and its absence is why the problem survived several rounds of
tuning undetected.

Evaluation applies no fixed-point rejection and no score substitution. The
`F <= n-2` bound inside the optimisers (which excludes the identity and nothing
else) is unchanged and applies everywhere.

## 7. Pre-flight check

`scripts/preflight_collapse_criterion.py`, run before any search. It enumerates
every pair of twin nodes in the training corpus -- exactly, by comparing
adjacency rows off the pair, covering both true and false twins -- builds the
transposition each pair admits, and asserts the criterion admits it.

Run on 2026-08-02 it **failed** on its first version and produced the `D = 0`
exemption of §1. It now passes: all 6 exact automorphisms are admitted, and
nothing else with `F > n/2` is.

**Residual, stated as a limitation.** The check covers exact automorphisms
reachable by a single transposition. A graph could in principle have a genuine
*near*-automorphism with `F > n/2` and small but nonzero `D`, which the
criterion would reject. Nothing cheap distinguishes that case from the
degeneracy -- both are "high F, small D" -- and on BA/ER/LRM graphs, which are
asymmetric almost surely away from twin structure, it is unlikely enough to
accept. Non-blocking; it goes in the manuscript's limitations.
