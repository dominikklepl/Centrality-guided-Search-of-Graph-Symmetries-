# Is the guidance actually on?

Draft text and caption for the supplementary table `tables/guidance_status.tex`,
kept here rather than in the manuscript because manuscript editing is a separate
pass. Every number in the paragraph below is a cell of the generated table, so
neither is hand-maintained.

## Why the table exists

Each guided arm has an "off" corner inside its own search space, reachable
without leaving the declared bounds: `centrality_weight` at its floor zeroes the
guidance term, `candidate_fraction` at 1.0 scans the full neighbourhood so the
mask excludes nothing, and every similarity denominator at its ceiling flattens
`M[i,j] = (|c_i - c_j| + beta)^-1` into a matrix that biases nothing. A search
that converges there has run the ablation and found nothing -- but it still
reports as a tuned guided arm, which is exactly what the first SGTS search did
(`candidate_fraction` 0.998, then tying plain TS on 73% of test graphs).

So a guided arm is not guided by construction, and the guidance-effect figures
cannot answer the question: an arm whose guidance is switched off is *identical*
to its unguided counterpart, and a figure showing them tied cannot distinguish
"guidance does nothing" from "no guidance was applied". The table reports the
adopted value of every guidance knob against the range it was searched over, so
the distinction is on the page.

## Reading it

The table is **numbers only** -- no cell is marked up and no column states a
verdict, because where a value is weak is a judgement the text makes, not one the
table should make for the reader. Four columns carry it:

* **Adopted** -- the value at the incumbent, i.e. what every reported run used.
* **Best decile** against **All trials** -- the mean of the knob over the best
  decile of feasible trials against the mean over all of them. This is the
  informative pair. An adopted value alone cannot separate a weak setting the
  search *chose* from a weak setting it was *walking away from*; the two say
  opposite things about whether the guidance carries information.
* **From inert** -- where the adopted value sits between the knob's inert bound
  (0) and its live bound (1), measured in the knob's own scale, which is log for
  the weights and the denominators. A linear reading of a log-uniform range would
  call everything below the midpoint inert.

`results/guidance_status.csv` keeps the derived flags the console report prints
(the inert-corner test, the direction the best decile pulls) for anyone who wants
them.

## Draft paragraph

> Guidance is meaningfully switched on for every reported guided arm, but not
> uniformly, and one arm carries only one of its two channels (Table SX). SGDE
> adopts a guidance weight of 3.6 of a searched [0.01, 5], and its best trials
> pull higher still. SGQSA adopts 0.056, which is 5.6% of the mean gradient
> magnitude the term is scaled against and a quarter of the way up its
> log-uniform range, though its best decile sits lower than the field: the
> guidance helps and the search wants it gentle. SGSA has no strength knob at
> all -- its similarity matrix always steers the move sampler, so its guidance
> has no off corner, and only the peakedness of that matrix is tuned; at the
> adopted `division_constant` of 0.28, 55% of candidate swap partners are
> floored to negligible probability and the preferred partner is 5.5 times
> likelier than uniform. SGTS is the split case: its mask is inert
> (`candidate_fraction` 0.997 excludes 16 of 4950 candidate pairs at n = 100)
> while its bias channel is live at 0.072 standard deviations of the candidate
> S', six times the value the previous generation adopted, and reorders the
> selected move at a third to two thirds of iterations -- almost always among
> moves the objective ranks equal, which is the tie-breaking role it was
> designed for.

Caption:

> **Table SX. Guidance is switched on, and how far.** For each guided arm, every
> parameter of its guidance, the range the tuning search declared for it, the
> value adopted, and the mean over the best decile of feasible trials against
> the mean over all of them. *From inert* is the adopted value's position
> between the parameter's inert bound (0) and its live bound (1) in the
> parameter's own scale. SGBASIN is omitted: its guided form is an experiment
> rather than a reported arm.

## Regenerating

The Optuna journals are pulled from the cluster into `runs/optuna/` (untracked,
81 MB), so the script runs here:

```bash
rsync -avhP --include='*/' --include='*.journal' --exclude='*' \
    umbriel:~/projects/finding-graph-symmetries/runs/optuna/ runs/optuna/
uv run python scripts/guidance_status.py --csv results/guidance_status.csv \
    --tex tables/guidance_status.tex
```

Re-run it after any tuning search finishes: the arm set is read off the journals,
so SGPSO's remaining trials and SGGA join the table by appearing, with no edit to
the script. Note that SGPSO's row is currently a **partial search** (88 of 200
declared trials) and must not be quoted as adopted until it finishes.

`--exclude basin` is the default and is what drops SGBASIN; pass `--exclude ""`
to include every arm.
