# Wiki schema

Page types in use and the frontmatter each carries. Kept deliberately small — this wiki
records literature and method provenance for the V2 revision, nothing else.

## `pages/sources/` — one page per reference

```yaml
---
type: source
key: taillard1991robust        # BibTeX key in 67851be11a3b6b283ba98815/references.bib, or "-"
title: ...
authors: [Surname, F.]
year: 1991
venue: Parallel Computing 17(4-5), 443-455
doi: 10.1016/S0167-8191(05)80147-4
local_pdf: literature/xxx.pdf  # or "-" if not stored, with a reason in the body
tags: [tabu-search, qap]
---
```

Body: **What it says** (two or three sentences), **What we take from it** (which file or
equation in this repository depends on it), **Licence / access** where it matters.

## `pages/methods/` — one page per implemented method

```yaml
---
type: method
key: tabu                       # the algorithm key used in solutions/ and results CSVs
sources: [taillard1991robust, glover1989tabu, paul2010]
code: src/tabu/
status: implemented | tuned | scored
---
```

Body: the algorithm as implemented, every departure from the published version and why, and
where its hyperparameters live.

## Conventions

- Filenames are kebab-case, matching `key` where one exists.
- Every page is listed in `index.md`; every write appends a line to `log.md`.
- Claims that a reviewer could challenge carry a date and a source.
