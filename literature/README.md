# Literature

Papers kept locally because the code adapts them directly. Everything here is either open
access or a preprint made available by the author. Nothing paywalled is stored.

| File | Reference | Where it came from |
|---|---|---|
| `glover1989_tabu_search_part1.pdf` | Glover, F. (1989). Tabu Search — Part I. *ORSA Journal on Computing* 1(3), 190–206. | Author's copy, `https://leeds-faculty.colorado.edu/glover/TS - Part I-ORSA-aw.pdf` |
| `glover1990_tabu_search_part2.pdf` | Glover, F. (1990). Tabu Search — Part II. *ORSA Journal on Computing* 2(1), 4–32. | Author's copy, `https://leeds-faculty.colorado.edu/glover/TS - Part II-ORSA-aw.pdf` |
| `paul2010_efficient_rots_sparse_qap.pdf` | Paul, G. (2010). An efficient implementation of the robust tabu search heuristic for sparse quadratic assignment problems. *European Journal of Operational Research* 209(3), 215–218. | arXiv preprint 1009.4880 |
| `pidnebesna2023_computing_approximate_symmetries.pdf` | Pidnebesna, A., Hartman, D., Pokorná, A., Straka, M., Hlinka, J. (2023). Computing approximate symmetries of complex networks. Published as *Information Systems Frontiers* (2025), doi:10.1007/s10796-025-10585-3, cited as `pidnebesna2025computing`. | arXiv preprint 2312.08042v1 |

## Not stored here

**Taillard, É. D. (1991). Robust taboo search for the quadratic assignment problem.
*Parallel Computing* 17(4–5), 443–455. doi:10.1016/S0167-8191(05)80147-4** — paywalled
(Elsevier). This is the algorithm `src/tabu/` implements and the only tabu-search reference
the manuscript needs to cite for the method itself.

**Taillard's reference implementation `tabou_qap.cpp`** — published by the author at
`http://mistic.heig-vd.ch/taillard/codes.dir/tabou_qap.cpp`, free for non-commercial use
with acknowledgement. The host serves HTTP only and was unreachable from both this machine
and umbriel on 2026-07-31 (connection timeout), so the file could not be mirrored here. The
implementation in `src/tabu/` was therefore written from the published descriptions rather
than ported line by line: Taillard (1991) for the algorithm, and Paul (2010) §2, which
restates Taillard's move-selection rules and gives the delta-evaluation formulas for a
symmetric matrix with a null diagonal — exactly our case — as equations (3) and (4).
`src/tabu/tabu.py` records the same acknowledgement in its module header.

## Why these

Glover (1989, 1990) introduce tabu search and are cited for the method's origin. Taillard
(1991) is the QAP-specific variant — full swap neighbourhood, delta matrix, randomised tabu
tenure, aspiration on improvement of the incumbent best — that our implementation follows.
Paul (2010) is the implementation reference: the delta formulas in `src/tabu/delta.py` are
its equations (3) and (4) with the flow and distance matrices both set to the adjacency
matrix, and the three move-selection rules in `src/tabu/tabu.py` are its §4 restatement of
Taillard's rules.
