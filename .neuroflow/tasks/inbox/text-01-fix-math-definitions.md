---
id: text-01
title: Correct the mathematical definitions
reviewers: [R2.1]
type: writing
effort: medium
priority: high
---

R2.1, all in Section 2.1 / Eqs 3-4:

1. **Density definition is corrupted.** For a simple undirected graph it should involve m
   and binomial(n, 2), not what is printed.
2. **Eq 3 conflates two things.** S(A, P) is defined including a min over P, but later
   S(A, P) is evaluated for individual candidate permutations. Separate the per-permutation
   score from the optimum over permutations, with distinct notation.
3. **Eq 4 is undefined at the identity permutation** — the denominator vanishes when
   F(P) = n. R3 and R4.5 raise the same edge case at F(P) = 1. State how the implementation
   handles it and make the definition, the metric, and the reported experiments consistent.

Check the code path in `src/utils/` for the actual guard used, and document that.
