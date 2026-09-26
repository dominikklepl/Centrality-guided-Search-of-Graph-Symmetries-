#!/usr/bin/env python
"""Number the rendered figures the way the paper does, and write the manifest.

The three Rmds write unnumbered figures into `figures/raw/`. A figure's number
is a property of where it goes in the paper, not of where it sits in a document --
main body 1..N, supplementary S1..SN -- and no single Rmd can assign it, because the
main figures come from three documents. So numbering happens here, once, after
the render:

    uv run python scripts/figure_placement.py           # number figures/ + write the manifest
    uv run python scripts/figure_placement.py --check    # exit 1 if any figure is unplaced

`figures/` top level then holds exactly the paper's set (`1_*.pdf` .. `8_*.pdf`,
`S1_*.pdf` .. `SN_*.pdf`) and nothing else; `figures/raw/` is the render's own output
and `figures/superseded/v1/` the V1 archive. Re-running is idempotent: the numbered
set is cleared and rebuilt from `raw/`, so a figure cannot survive under an old number.

Tiers come from filename patterns, never from numbers, so inserting a figure shifts
the numbers and changes nothing else. Every file under `raw/` must match exactly one
rule -- an unmatched file is an error, not a default tier, because a figure with no
declared placement is the failure mode this exists to prevent.

The main-body order is the order of the rules below, which is the order the argument
is made in. Within the supplement, rules order first and document order (from
`figures/raw/INDEX.txt`) breaks ties.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "figures"
RAW = FIGDIR / "raw"
OUT = ROOT / "docs" / "figure_placement.md"

MAIN, APPENDIX, COMPANION = 1, 2, 3

# (tier, regex on the raw name, reason). First match wins, so order is priority order:
# the raw-S and with-random exceptions must precede the generic rules they narrow.
# APPENDIX and COMPANION are both numbered S1..SN -- one supplement, not two -- and
# differ only in ordering and in what the reason says.
RULES: list[tuple[int, str, str]] = [
    # --- main body, in the order the paper argues -------------------------------
    # V1's structure, extended to the fourth family: three method comparisons, one
    # Nemenyi figure, then the system figures. Every one is a member of the
    # per-family grid whose remaining cells are the supplement, in the same form --
    # so the supplement is the rest of the same object, not a different kind of
    # picture. Figures that merge or re-express a family (the cross-family CD) are
    # supplementary companions.
    #
    # The guidance effect keeps V1's form -- a dodged boxplot per family, base method
    # on the x axis, one box per arm -- extended to the fourth family and to the third
    # arm. ER, LRM and MMM are main body; BA is supplementary because it says what ER
    # says. The two families with a difficulty axis fix the density per figure, as V1
    # did -- the full (size x density x rung) grid is twice as tall as a main-text
    # figure can be -- and d=40% (30% for the MMM) is the main-body density, matching the cross-method
    # comparisons. No test is drawn: where the ablation matters it is one-sided by an
    # order of magnitude.
    (MAIN, r"^centrality_gain_boxplot_ER_S_FP\.", "guidance ablation on ER, the family with no planted orbit"),
    (MAIN, r"^centrality_gain_boxplot_LRM_40_S_FP\.", "guidance ablation along the LRM rewiring ladder"),
    (MAIN, r"^centrality_gain_boxplot_MMM_30_S_FP\.", "guidance ablation along the MMM perturbation ladder, the family where guidance is decisive"),
    # The per-condition test behind those boxplots, summarised: median effect size
    # per contrast and graph family, with the counts of conditions that reach
    # significance either way. It replaces the 45-row ablation table.
    (MAIN, r"^guidance_ablation_effect\.", "guidance ablation summarised as an effect size per contrast and graph family"),
    (MAIN, r"^ER_boxplot_S_FP_no_random\.", "method comparison on ER, the family with no planted orbit"),
    (MAIN, r"^LRM_density40_boxplot_S_FP_no_random\.", "method comparison along the LRM rewiring ladder"),
    (MAIN, r"^MMM_density30_boxplot_S_FP_no_random\.", "method comparison along the MMM perturbation ladder"),
    (MAIN, r"^CD_headline_hardest_cell\.", "the ranking with the difficulty rung fixed at the hardest and the family varying, one Nemenyi panel per family"),
    (MAIN, r"^CD_ladder_LRM\.", "the ranking at every LRM rung, one Nemenyi panel per rung, size and density fixed a priori"),
    # The MMM planted-map distance is part of the method comparison, so it shows one
    # variant per algorithm like every figure after the guidance section; the
    # every-arm form, which the guidance claim rests on, is an `_all_arms` companion.
    (MAIN, r"^planted_recovery_distance_MMM\.", "Cayley distance to the planted MMM map, one variant per algorithm, in the method comparison"),
    (MAIN, r"^fixed_points_hardest\.", "F/n against the 0.25n cap, at the hardest cell of each family"),
    (COMPANION, r"^fixed_points_by_method\.", "F/n against the 0.25n cap, pooled over every cell"),
    (MAIN, r"^execution_times\.", "cost of the comparison"),
    # The real-data section is three figures on one dataset, in the order it argues:
    # does the search find the mirror, how close does it get when it does not, and
    # what the win is bought with. Each answers a question the S' distribution alone
    # cannot, which is why the section is not one figure.
    (MAIN, r"^real/real_data_headline\.", "does the search find the hemispheric mirror"),
    (MAIN, r"^real_sc/near_miss\.", "how far a non-homologous map lands from the homologue, graded against the identity"),
    (MAIN, r"^real_sc/fp_cost\.", "what the win over pi_LR is bought with -- fixed points against the 0.25n cap, and the same call with derangements only"),
    # The per-region map is a 45-row heatmap. It is the record behind two sentences
    # of the text and cannot be read at main-body size, so it is a companion: the
    # reported form is one method and one fate, the full one every arm and both.
    (COMPANION, r"^real_sc/node_anatomy\.", "which homologous pairs the reported taboo search mirrors, by macro-anatomical lobe"),
    (COMPANION, r"^real_sc/node_anatomy_full\.", "the same map for every reported arm, with the frozen rate beside the homologue rate"),

    # --- supplement: re-expressions of a main-body figure -----------------------
    # Every comparison figure plots ONE variant per method -- the similarity-guided
    # one wherever the method has it. These are the same panels with every variant
    # shown, so the reduction is checkable rather than asserted. Must precede the generic
    # comparison rules, which key on a literal dot after the tag.
    (COMPANION, r"_all_arms\.", "every arm of every method, the unreduced form of the comparison figure of the same name"),
    (COMPANION, r"^CD_ladder_MMM\.", "the MMM rung ladder in the main-body form, for the family the main body shows as a comparison boxplot"),

    # --- supplement: raw-S and with-random companions ---------------------------
    # Raw S is the same rows without the fixed-point normalisation, so it is a
    # companion of the S' figure of the same name, cited beside it.
    (COMPANION, r"_S(_no_random)?\.", "raw-S companion of the S' figure of the same name"),
    (COMPANION, r"^fixed_points\.","unnormalised form of the fixed-point figure, superseded by the main-body one"),
    (COMPANION, r"^real_sc/supp_cd_[0-9]", "per-density panel of the merged SC Nemenyi ladder"),

    # --- supplement: the record a reviewer checks the main body against ---------
    # Scalability past n=100. Cost only: the probe spends a fixed wall-clock
    # budget rather than the adopted parameters, so its scores are not comparable
    # to any tuned table and are not plotted.
    (APPENDIX, r"^scalability_cost\.", "budget units per second against n, log-log, with n^2 and n^3 reference slopes"),
    (APPENDIX, r"^scalability_memory\.", "resident memory against n for the same probe"),
    # Recovery of the planted map: accuracy only where the map is an exact
    # automorphism, distance everywhere else -- two figures because the two rungs
    # answer different questions and must not share an axis.
    (APPENDIX, r"^planted_recovery_exact\.", "share of restarts returning the planted map at the unperturbed rung"),
    (APPENDIX, r"^planted_recovery_distance_LRM\.", "Cayley distance to the planted map, per restart, at each rung of the graph family's perturbation axis, against a derangement null"),
    # Which BASIN component carries the margin. One panel per family,
    # per-cell median shift against the reference arm; the per-cell test and the
    # cell counts are the table, not the figure.
    (APPENDIX, r"^basin_ablation_delta\.", "per-arm shift in S' against the adopted BASIN configuration, one component removed at a time"),
    (APPENDIX, r"^centrality_gain_boxplot_BA_S_FP\.", "guidance ablation on BA, the remaining unplanted family"),
    (APPENDIX, r"^centrality_gain_boxplot_(LRM|MMM)_15_S_FP\.", "guidance ablation at the other density, the remaining cells of the main-body ablation figure"),
    (APPENDIX, r"^CD_(ER|BA|LRM|MMM)", "CD ladder, one figure per family x difficulty rung"),
    (APPENDIX, r"_boxplot_S_FP_no_random\.", "the comparison grid, the remaining family x density cells of the main-body figures"),
    (APPENDIX, r"_boxplot_S_FP\.", "same comparison with the random baseline, so the gap is visible"),
    (APPENDIX, r"^stability\.", "restart-to-restart spread per method"),
    (APPENDIX, r"^real_sc/supp_cd_all_densities\.", "merged SC Nemenyi ladder over the four proportional densities"),
    (APPENDIX, r"^real_sc/headline_sprime\.", "per-method S' distribution -- panel B of the headline carries the comparison against pi_LR"),
    (APPENDIX, r"^real_sc/fp_arms\.", "capped against fp=0 arm -- is the win bought with fixed points"),
    (APPENDIX, r"^real_sc/quality_vs_homology\.", "S' against homologue rate, per method"),
    (APPENDIX, r"^real_sc/supp_omst_sprime\.", "the OMST ladder beside the proportional one"),
    (APPENDIX, r"^real_sc/node_agreement\.", "which ROIs are mapped to their homologue"),
    (APPENDIX, r"^real_sc/homologue_spread\.", "per-subject spread of the homologue rate"),
    # The magnitude behind the headline's panel (b), which reports how *often* pi_LR is
    # beaten or tied. Median S'/S'(pi_LR) along the density ladder -- how much the win
    # is worth, once the frequency question is answered.
    (APPENDIX, r"^real/sprime_ratio_ladder\.",
     "median S' relative to pi_LR along the density ladder"),
    (APPENDIX, r"^bench/bench_sprime\.", "S' over restarts per benchmark network"),
    # The graded companion to the headline's exact-hit rate: how far a miss landed,
    # in the network's own edges. Without it a 0% bar and a near miss look identical.
    (APPENDIX, r"^bench/bench_distance\.",
     "distance from an exact automorphism, per restart"),
]

NUMBERED = re.compile(r"^(?:S?\d+)_")


def raw_name(p: Path) -> str:
    """Path relative to figures/raw, which is what the rules match on."""
    return p.relative_to(RAW).as_posix()


def classify(name: str) -> tuple[int, str] | None:
    for tier, pattern, reason in RULES:
        if re.search(pattern, name):
            return tier, reason
    return None


def document_order() -> dict[str, int]:
    """Position of each figure in the order analyse.Rmd wrote it, for tie-breaking."""
    idx = RAW / "INDEX.txt"
    if not idx.exists():
        return {}
    order = {}
    for i, line in enumerate(ln.strip() for ln in idx.read_text().splitlines()):
        if line:
            order[line.removeprefix("figures/raw/")] = i
    return order


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="do not write; exit 1 if any figure under figures/raw is unplaced")
    args = ap.parse_args()

    if not RAW.is_dir():
        print(f"{RAW.relative_to(ROOT)} does not exist -- render the Rmds first",
              file=sys.stderr)
        return 1

    figs = sorted(p for p in RAW.rglob("*")
                  if p.is_file() and p.suffix in {".pdf", ".png"})
    order = document_order()
    placed, unplaced = [], []
    for p in figs:
        name = raw_name(p)
        hit = classify(name)
        if hit is None:
            unplaced.append(p)
            continue
        tier, reason = hit
        rule = next(i for i, r in enumerate(RULES) if re.search(r[1], name))
        placed.append({"src": p, "name": name, "tier": tier, "reason": reason,
                       "rule": rule, "doc": order.get(name, 10_000)})

    for p in unplaced:
        print(f"unplaced: {p.relative_to(ROOT)}", file=sys.stderr)
    if args.check:
        print(f"{len(placed)} placed, {len(unplaced)} unplaced")
        return 1 if unplaced else 0
    if unplaced:
        print("refusing to number an incomplete set; add a rule per file above",
              file=sys.stderr)
        return 1

    placed.sort(key=lambda r: (r["tier"], r["rule"], r["doc"], r["name"]))
    n_main = n_supp = 0
    for r in placed:
        if r["tier"] == MAIN:
            n_main += 1
            r["label"] = str(n_main)
        else:
            n_supp += 1
            r["label"] = f"S{n_supp}"
        # Flatten raw/'s subdirectories into the name, except where the basename
        # already starts with its directory (real/real_data_headline).
        sub, _, base = r["name"].rsplit(".", 1)[0].rpartition("/")
        stem = base if not sub or base.startswith(f"{sub}_") else f"{sub}_{base}".replace("/", "_")
        r["dst"] = FIGDIR / f"{r['label']}_{stem}{r['src'].suffix}"

    # Clear the previous numbering before writing the new one, so a figure that moved
    # tier or vanished from the render cannot survive under its old number.
    for p in FIGDIR.iterdir():
        if p.is_file() and NUMBERED.match(p.name):
            p.unlink()
    for r in placed:
        shutil.copy2(r["src"], r["dst"])

    lines = [
        "# Figure placement",
        "",
        "Generated by `scripts/figure_placement.py` -- do not edit. Re-run it after every",
        "render: the Rmds write unnumbered figures into `figures/raw/`, and the numbers",
        "below are assigned here, because the main-body figures come from three documents.",
        "",
        f"Main body {1}..{n_main}, supplementary S1..S{n_supp}. `figures/` top level holds",
        "exactly this set. `figures/raw/` is the render's own output and `figures/superseded/v1/`",
        "the byte-identical V1 archive the response letter points at.",
        "",
        "Nothing is dropped: where two figures show the same rows two ways -- raw *S* beside",
        "*S'*, with-random beside `no_random` -- both are here, and the main-body one names the",
        "other as its companion rather than replacing it.",
        "",
    ]
    for tier_set, head in ((("main",), f"Main body ({n_main})"),
                           (("supp",), f"Supplementary ({n_supp})")):
        group = [r for r in placed
                 if (r["tier"] == MAIN) == (tier_set[0] == "main")]
        lines += [f"## {head}", "", "| # | file | why |", "|---|---|---|"]
        for r in group:
            lines.append(f"| {r['label']} | `{r['dst'].relative_to(ROOT)}` | {r['reason']} |")
        lines.append("")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines))
    print(f"numbered {len(placed)} figures: {n_main} main, {n_supp} supplementary "
          f"-> {FIGDIR.relative_to(ROOT)}/, manifest {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
