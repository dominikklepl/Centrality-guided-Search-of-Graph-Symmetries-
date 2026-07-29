---
id: compute-05
title: Report planted-symmetry recovery accuracy for LRM
reviewers: [R2.4]
type: experiment
effort: small
---

LRM graphs have a known planted correspondence, so report recovery accuracy of that
permutation, not only the objective value: similar S can correspond to very different
permutations. The permutations are already stored per run in
`solutions/{method}/{type}/Permutations/*.csv`, so this is a post-hoc analysis over
existing V1 output — no re-running needed for the methods already computed.
