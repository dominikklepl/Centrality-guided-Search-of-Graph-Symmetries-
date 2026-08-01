---
type: source
key: taillard1991robust
title: Robust taboo search for the quadratic assignment problem
authors: [Taillard, É. D.]
year: 1991
venue: Parallel Computing 17(4-5), 443-455
doi: 10.1016/S0167-8191(05)80147-4
local_pdf: "-"
tags: [tabu-search, qap, metaheuristics]
---

## What it says

Adapts tabu search to the quadratic assignment problem with fewer parameters than the
earlier adaptations and without problem-specific tuning — hence "robust". The search scans
the full swap neighbourhood each iteration, evaluated in O(1) per move from a maintained
delta matrix; a swap is forbidden for a tenure drawn uniformly from `[0.9n, 1.1n]` iterations;
a forbidden move is taken anyway if it improves the best solution found so far (aspiration).
The paper also gives two parallelisations and a random-instance generator. It remains the
reference tabu heuristic for the QAP.

## What we take from it

The algorithm implemented in `src/tabu/`. Tenure range, the three move-selection rules and
the aspiration criterion are Taillard's; the delta formulas we code are the symmetric
null-diagonal specialisation stated in [[paul2010]].

Cited in the manuscript as the origin of the tabu-search baseline. Tabu search itself is
credited to [[glover1989tabu]].

## Licence / access

Paywalled at Elsevier, so no copy is stored in `literature/`. Taillard publishes a reference
implementation, `tabou_qap.cpp`, at

    http://mistic.heig-vd.ch/taillard/codes.dir/tabou_qap.cpp

free for non-commercial use with acknowledgement. That host serves HTTP only and timed out
from both the workstation and umbriel on 2026-07-31, so the file could not be mirrored and
the implementation was written from the published descriptions instead. `src/tabu/tabu.py`
carries the acknowledgement and the URL in its module header.
