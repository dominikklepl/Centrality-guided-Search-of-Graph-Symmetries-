---
id: compute-07
title: Correct the SA/SGSA acceptance rule and feasible set, then rerun
reviewers: [self-identified]
type: experiment
effort: large
blocks: [analysis-01, admin-01, text-02, text-08]
status: decided 2026-07-29, code in progress
---

Not raised by any reviewer. Found while tracing the `RuntimeWarning: invalid value
encountered` at `src/annealing/sa_eigenvector_two_step.py:127`.

## The defect (three parts)

1. **Metropolis tested the wrong quantity.** `anneal()` accepts/rejects on `dE`, the raw
   structural difference returned by `diff()`. The fixed-point rescale

       E = E * (N(N-1) - lfp(lfp-1)) / (N(N-1) - fp(fp-1))

   is applied *after* the test and only gates `if E < self.best_energy`. So the
   fixed-point normalisation decided which visited state got **recorded** and never a
   single accept/reject. The manuscript says otherwise -- line 315 of
   `approx_sym_ga_ann.tex`: "accepted if it improves the objective, i.e.
   $\mathcal{S}(A,P') \le \mathcal{S}(A,P)$", line 335: "evaluated using the standard SA
   acceptance rule", and the objective is $\mathcal{S}'$ (Eq. `eq:s_fp_value`, line 266;
   line 549 confirms all results use it). Code/text mismatch, i.e. a bug.

2. **The fixed-point guard in `move()` suppresses but does not forbid.** Candidate weights
   go through `max(self.probability_constant, energy_diff)`, which lifts the guard's zeros
   back off the floor. Measured at the tuned `probability_constant=0.00251`: n=20 leaves
   ~2.7/20 forbidden swaps holding 1.08% of the probability mass (13.40% under uniform),
   n=50 ~2.9/50 at 0.50% (5.89% uniform). Roughly 300 fixed-point-creating proposals per
   30000-step run, with nothing in acceptance opposing them.

3. **The identity permutation poisons the run.** The identity globally minimises the raw
   objective ($A = IAI^{T}$), so a fixed-point-blind descent is attracted to it. At
   $F = n$ the denominator $N(N-1) - F(F-1)$ is 0, the rescale gives `inf`, and `0 * inf`
   gives `nan` once D also reaches 0. `prevEnergy` becomes `nan` permanently and
   `best_state` freezes for the remainder of the run. Rates over 20 runs: BA n=20 d15
   1/20, BA n=20 d40 5/20 (~89% median step budget lost), 0/20 at n=50 and n=100 (the
   identity is out of reach in 30000 steps). At n=20 the tracked `E` is *anti*-correlated
   with the true objective (corr -0.7898); at n=50 it is exact (corr 1.0000).

**Published V1 numbers are not contaminated.** `Min_Fixed_Points` never reaches *n* in any
of the 1092 rows per method, and `annealing()` recomputes the reported score from scratch
via `SA.energy()` on the returned `best_state`. The damage is wasted search, not wrong
scores.

## The ablation confound (why this is not optional)

`src/annealing/sa.py:89-90` keeps the hard cap `if temp > self.mfp: return False` live with
`mfp=0`, so plain SA only ever visits fixed-point-free permutations -- published
`Min_Fixed_Points` is 0 in all 1092 annealing rows. `sa_eigenvector_two_step.py` comments
that cap out and passes `mfp=inf`; published SGSA fixed points average 7.3 at n=20 and
reach 46 at n=100. SA is presented as SGSA-minus-guidance (line 327: "we retain the SA
framework of Liu2020 but replace random transpositions with an informed move proposal"),
so the reported guidance effect is confounded with a change of feasible set. Fixing this
is a prerequisite for the paper's guidance claim, not an extra variant.

## Decision (Dominik, 2026-07-29): replace, do not add a new method

Correct both modules in place, keep the names **SA** and **SGSA**, report only corrected
numbers in the manuscript, put the full defect description in the response letter. Not
minting `SA-S'`/`SGSA-S'`, because that would legitimise the buggy variant as a method and
the paper already defines the method by Eq. `eq:s_fp_value`. SGSA is also not one of the
paper's claimed contributions (line 795 credits SGGA and BASIN).

## The fix

* **Metropolis on $\Delta\mathcal{S}'$.** D is tracked incrementally exactly as before
  (verified to match `energy()` exactly at n=50: corr 1.0000, max abs diff 0.000), F is
  tracked incrementally by `check_fp`, and $\mathcal{S}' = 4D/(N(N-1)-F(F-1))$ is formed
  fresh each step.
* **Bar the identity, and the division by zero disappears with no clamp.** No permutation
  has exactly $n-1$ fixed points, so $F \in \{0..n-2\} \cup \{n\}$. Excluding the identity
  gives $N(N-1) - F(F-1) \ge N(N-1) - (N-2)(N-3) = 4N-6 > 0$, strictly positive.
  Reinstating the cap with `mfp = N-2` is therefore sufficient. Fixed points stay fully
  allowed, as $\mathcal{S}'$ intends.
* **Same `mfp` in both variants**, so SA is genuinely SGSA-minus-guidance.
* `move()`, `diff()`, `rewire()` and `energy()` untouched, so the guidance behaviour that
  distinguishes the two is unchanged.

Retune is mandatory: the submitted code annealed on integer-valued $\Delta D$, the
corrected code on $\Delta\mathcal{S}' \sim 10^{-3}$. The V1 temperature is meaningless on
that scale. Guidance parameter ranges kept identical to the V1 SGSA search so any change
in tuned guidance strength is attributable to the corrected acceptance rule.

## Expected consequences (weigh when reading the new numbers)

* **Corrected SGSA may score worse at n=20 than the submitted version.** V1 SGSA leaned on
  fixed points there: mean fp 7.3/20, and within SGSA corr(fp, $\mathcal{S}'$) = -0.461 at
  n=20 ($\mathcal{S}'|_{fp=0} = 0.1431$ vs $\mathcal{S}'|_{fp>0} = 0.1125$), against
  +0.104 at n=50 and +0.274 at n=100. With the penalty actually steering, that route
  closes. Direction of the SGSA-over-SA result should survive; magnitude probably shrinks.
* **No V1 annealing numbers survive in the paper.** All SA/SGSA cells and every figure
  involving them regenerate; statistical tests rerun.

The load-bearing claim was checked against V1 data before deciding, and holds:

| comparison | n=20 | n=50 | n=100 | all |
|---|---|---|---|---|
| $\mathcal{S}'$: SA / SGSA / SGSA wins | 0.1387 / 0.0912 / 97.4% | 0.1277 / 0.1101 / 79.5% | 0.1650 / 0.1444 / 71.6% | 0.1452 / 0.1221 / **78.7%** |
| raw $\mathcal{S}$: SA / SGSA / wins | 0.1387 / 0.0808 / 98.1% | 0.1277 / 0.1080 / 82.7% | 0.1650 / 0.1442 / 72.4% | 0.1452 / 0.1196 / 80.5% |
| fp=0 only, naive (SA best-of-5) | 0.1372 / 0.1392 / 15.3% | 0.1216 / 0.1085 / 54.1% | 0.1563 / 0.1350 / 56.8% | 0.1391 / 0.1231 / 52.8% |
| fp=0 only, budget-matched (SA best-of-k) | 0.1454 / 0.1392 / 78.0% | 0.1247 / 0.1085 / 79.0% | 0.1573 / 0.1350 / 73.5% | 0.1416 / 0.1231 / **76.3%** |

The naive fp=0 row is budget-confounded: SGSA yields fp=0 in only 12.56% of runs at n=20
(46.50% n=50, 55.04% n=100), so it has 1.66/2.69/3.07 eligible restarts against SA's 5.
Matching k restores the margin.

## Steps

1. [x] Corrected `anneal()` lives in the shared `src/annealing/sprime.py`, mixed into
       both `SymmetryAproximator` classes; `check_fp` cap active in both, `mfp = N-2`
       by default. Commit `9d80ecc`.
2. [x] Retunes submitted 2026-07-29 (jobs 44701 SA, 44702 SGSA), temperature range
       shifted to 1e-5..1e-1 log-scaled, guidance ranges unchanged. The earlier
       `sa_sprime` / `sa_centrality_sprime` searches ran on V1 code and are superseded
       -- moved to `runs/optuna/superseded/` and `hyperparameters/superseded/` on the
       cluster rather than deleted.
2b.[ ] **Budget-matched run (text-12) must be resubmitted.** Job 44700 was killed at
       31/112 rows: its workers import the annealing modules lazily, so syncing the
       corrected code under a running job would have mixed V1 and corrected SA/SGSA
       cells. Partial output kept at `runs/budget/aborted/budget_core1_*_contaminated.csv`.
       Resubmit after step 2 finishes, so the budget run uses corrected and retuned
       SA/SGSA. QSA and BASIN cells are unaffected by the change but are rerun anyway
       for a single consistent CSV.
3. [ ] Rerun `run_annealing.py --all` and `run_annealing_centrality.py --all`.
4. [~] Clamp-only rerun of V1 SGSA as a robustness check (no retune) -- isolates
       "identity poisoning removed" from "objective corrected". For the response
       letter; escalate to the manuscript only if n=20 moves materially.
       Implemented as `src/annealing/sa_centrality_clamponly.py` (the submitted
       module, `mfp = N-2` its only functional change, verified by diff) driven by
       `scripts/clamp_only_control.py`, which writes one CSV to `runs/control/`
       rather than a solutions/ tree. Runs with the **V1** hyperparameters: the
       question is what the submitted configuration would have produced had its
       runs not died. Submitted as job 44715. Commit `7a10f83`.

   **Pilot result (20 runs, BA n=20 d40 graph 0, worst-affected case):**

   | | identity reached | mean S' | min S' | mean fp |
   |---|---|---|---|---|
   | as submitted | yes (warnings fire) | 0.1457 | 0.1196 | 3.9 |
   | clamp-only | no | 0.1479 | 0.1196 | 3.8 |

   The identity *is* reached mid-run, but the returned solution is never the
   poisoned one, and clamping left the mean marginally worse and the minimum
   identical. **This revises the framing above:** the budget was genuinely lost,
   but the damage to the reported score is smaller than the lost-step count
   implies, because `best_state` was already good by the time the run froze and
   annealing's late low-temperature steps contribute little. One graph, so treat
   as provisional until 44715 lands -- but if it holds, the response letter can
   say the defect wasted search without materially depressing the published SGSA
   numbers, which is a far easier disclosure than the reverse. It also means any
   V1-to-V2 difference is attributable to the objective correction and retune
   rather than to the clamp.

4b.[ ] SA temperature boundary check. The S'-tuned SA optimum is 2.84e-5 against
       a 1e-5 search floor -- within 3x, so a truncated optimum cannot be ruled
       out from the search alone. `hyperopt_common.temp_range()` makes the bounds
       overridable (`SYM_TEMP_MIN`/`SYM_TEMP_MAX`) and `pbs/hyperopt.pbs` gained
       `LABEL`, which gives a variant search its own journal, study name and
       output directory so it cannot clobber the parameters already in use.
       Submitted as job 44714 with a 1e-8 floor, writing to
       `hyperparameters/sa_hyperopt_sprime_wide/`. If the optimum runs to the new
       floor, corrected SA is effectively greedy descent -- itself reportable, and
       it would change how the ablation is described.
4c.[x] **Clamp-only control complete (job 44715, 5460 rows, whole test set).**
       Best-of-5 S' against the published SGSA, paired by graph:

       | n | clamp-only S' | published S' | clamp-only fp | published fp |
       |---|---|---|---|---|
       | 20 | 0.1017 | 0.1050 | 4.56 | 7.33 |
       | 50 | 0.1115 | 0.1127 | 1.74 | 3.91 |
       | 100 | 0.1446 | 0.1446 | 1.13 | 1.39 |

       The pilot holds at full scale, and in the favourable direction: barring
       the identity leaves the score essentially unchanged (marginally better at
       n=20 and n=50, identical at n=100) while roughly halving the fixed-point
       counts. So the defect wasted search budget without materially depressing
       the published numbers, and any V1-to-V2 difference is attributable to the
       objective correction and the retune rather than to the clamp. Write it
       that way; do not inflate it.

4d.[x] **SA temperature boundary check complete (job 44714).** With the floor
       dropped to 1e-8 the optimum moved *up*, to 9.82e-5 (against 2.84e-5 on the
       1e-5 floor), writing to `hyperparameters/sa_hyperopt_sprime_wide/`. The
       optimum did not run to the new floor, so the original search was not
       truncated and corrected SA is not degenerating into greedy descent. Keep
       `sa_hyperopt_sprime` as the production parameters and cite the wide search
       only as the boundary check.

5. [ ] Regenerate tables/figures and rerun the tests (analysis-01).

## Manuscript changes required (text side)

Keep minimal -- the paper already describes the corrected behaviour. Wrap in `\new{}`:

* **§ss:sim_anneal** -- one sentence making explicit that acceptance operates on
  $\mathcal{S}'$ (Eq. `eq:s_fp_value`) and that permutations with $\mathrm{tr}(P)=n$ are
  excluded from the search, which keeps the denominator positive. Do **not** describe the
  bug here.
* **§ss:sim_anneal / implementation** -- state that SA and SGSA search the same feasible
  set and differ only in the proposal distribution, so GA-vs-SGGA and SA-vs-SGSA are both
  clean guidance ablations.
* Any sentence quoting SA/SGSA numbers, the SGSA fixed-point counts, or the SA-vs-SGSA
  margin -- update after step 5. Check the abstract and conclusions too.
* Do **not** introduce `SA-S'`/`SGSA-S'` acronyms; the names stay SA and SGSA.

## Response-letter content (admin-01)

Own it explicitly, under its own numbered heading rather than buried in a reviewer reply
(no reviewer raised it):

* All three defect parts above, with the measured rates.
* That the published scores were recomputed from scratch and so were never wrong, only
  produced by a search that wasted part of its budget.
* The feasible-set asymmetry and why equalising it was necessary for the ablation.
* The $4N-6 > 0$ argument, so the reviewers can see the fix is exact rather than a clamp.
* Before/after table for SA and SGSA, plus the clamp-only intermediate from step 4.
* Honest statement if the n=20 SGSA margin shrinks.
* If the step-4 pilot holds at full scale, state plainly that the published scores
  were not materially depressed by the defect -- do not overstate the harm to make
  the disclosure look more diligent.

See also `.neuroflow/reasoning/general.json` entries 11 and 12.
