---
id: text-02
title: Resolve inconsistencies in the algorithm descriptions
reviewers: [R2.2]
type: writing
effort: medium
priority: high
---

R2.2:

1. **Sign error, Sec 3.4.** The GA minimises f(P) = S(A,P) - 10*C(P) with C(P) a
   non-negative centrality mismatch. As written, minimisation *rewards* larger centrality
   mismatch — the opposite of the stated purpose of similarity guidance. Either the sign or
   the description is wrong. Check `src/genetic_algorithm/` against the text.
2. **D(P) is undefined.** Sec 3.4 later refers to selecting the lowest D(P) with no definition.
3. **BASIN row-normalisation, Sec 3.5.** Row-normalising S and T after each update makes the
   Frobenius-norm penalty effectively constant if all rows keep unit norm. Explain or fix.
4. **Greedy row-wise projection** needs clarification: independent row maxima need not form a
   valid permutation. State what the implementation actually does (`eval_mode="hungarian"`
   suggests Hungarian assignment is used, not greedy argmax — reconcile text and code).

This one is code-vs-text verification, not just prose. Treat any real sign error as a
potential results issue, not a typo.
