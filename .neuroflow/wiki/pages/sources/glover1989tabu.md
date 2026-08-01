---
type: source
key: glover1989tabu
title: "Tabu Search — Part I"
authors: [Glover, F.]
year: 1989
venue: ORSA Journal on Computing 1(3), 190-206
doi: 10.1287/ijoc.1.3.190
local_pdf: literature/glover1989_tabu_search_part1.pdf
tags: [tabu-search, metaheuristics]
---

## What it says

The founding statement of tabu search: a local search that accepts the best move in a
neighbourhood even when it worsens the objective, and prevents cycling with a short-term
memory of recently made moves (the tabu list), overridden by an aspiration criterion when a
forbidden move would improve on the best solution found. Part II (1990,
`literature/glover1990_tabu_search_part2.pdf`) adds the longer-term intensification and
diversification memories, which our implementation does not use. The term itself was coined
earlier, in Glover (1986), *Future paths for integer programming and links to artificial
intelligence*, Comput. Oper. Res. 13(5), 533-549.

## What we take from it

Nothing operational — the concrete algorithm is [[taillard1991robust]]. Cited once in the
manuscript, for the origin of the method.

## Licence / access

Author's own copy, downloaded 2026-07-31 from
`https://leeds-faculty.colorado.edu/glover/`.
