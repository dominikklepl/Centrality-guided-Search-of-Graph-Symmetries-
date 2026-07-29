---
id: compute-02
title: Add at least one real-world network case study
reviewers: [R2.4, R3, R4.1]
type: experiment
effort: large
status: scope decided 2026-07-29
---

## DECISION (Dominik, 2026-07-29)

Do **both** levels:

1. **Benchmark set** — 5-10 public networks across domains (social, transport,
   biological, citation), n approx 50-500, from Network Repository or KONECT. Purpose:
   show the method ranking established on synthetic graphs transfers to real topologies.
2. **Connectome case study (headline)** — one *public* parcellated connectome release
   (HCP / Budapest reference connectome / UCLA-type public atlas-level matrices).
   Test whether the recovered permutation aligns with the known left-right homotopic
   mapping, which gives an interpretable partial ground truth on real data and cashes
   the brain-connectivity motivation criticised by R2.4, R3 and R4.1.

Data constraint: public, already-anonymised, atlas-level matrices only. No institute or
collaborator (cobrain / NUDZ ESO) data — it cannot leave our servers and reviewers could
not re-run it.

Note real networks have no known full automorphism, so outside the hemispheric mapping
the comparison is S'-based only. Do not let the text imply recovered ground truth where
there is none.

Three of four reviewers raise this. The intro/conclusion motivate brain connectivity and
dynamical networks, but only synthetic ER/BA/LRM graphs are evaluated.

Either add real networks (biological, brain, social, transport, communication, citation)
or substantially temper the applied claims. Given the brain-connectivity motivation and
the group focus (cobragroup/cobrain), a connectome is the natural choice.

Cheap credible sources: Network Repository, KONECT, or a standard connectome parcellation.
