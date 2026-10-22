"""Guard the manuscript and the reply against drifting away from the result CSVs.

Run by the pre-commit hook of the Overleaf repo whenever the manuscript or the reply is
staged, and by hand after any change to ``results/``:

    uv run --frozen python scripts/check_paper_numbers.py [paper_dir]

Four checks, exit status 1 if any fails:

1. Tables. Every row of each table rendered from the CSVs (``tables/*.tex``, written
   by ``analyse.Rmd`` / ``analyse_bench.Rmd``) must appear verbatim in the manuscript.
   The manuscript tables are pasted copies, and a re-render that is not pasted, or a
   hand edit of a pasted cell, is what this catches. Captions and header rows are not
   compared; they are edited in the manuscript.
2. Claims. Each prose claim in ``CLAIMS`` is recomputed from the CSVs. A claim is
   checked only while its anchor text is in the manuscript, and fails if the anchor is
   there but the data no longer support it. Add one whenever a sentence quotes a
   share, count or ranking; ``verify-manuscript-numbers-from-csv`` is why.
3. Reply. Every decimal number and percentage in the reply must also appear in the
   manuscript, so a number edited in one is caught in the other. Numbers that only
   quote the reviewers are listed in ``REPLY_ONLY``.
4. Cross-references. Every \\cite, \\ref and reply ``M-`` ref resolves, labels are
   unique, and the abstract word count the reply states is within ``WORDS_TOL``.

Why not the value-set check of the Multimodal-GNN project (flag any number no CSV
can produce)? Here the summary CSVs hold ~30k values, so a random 3-4 decimal number
matches by chance about 90% of the time; that check would pass almost anything.
"""
import glob
import re
import sys
from pathlib import Path

import pandas as pd

PAPER = Path(sys.argv[1] if len(sys.argv) > 1 else "67851be11a3b6b283ba98815")
MAIN = PAPER / "approx_sym_ga_ann.tex"
LETTER = PAPER / "reply_ASOC-D-26-03956.tex"

# Rendered tables that are pasted into the manuscript. ablation_cells_* and
# guidance_status are working tables and are not in the paper.
TABLES = ["bench", "bench_guidance", "comparison_median_iqr", "family_ranks",
          "hyperparameter_searches", "planted_recovery", "real_sc",
          "real_sc_agreement", "real_sc_map"]

# Numbers the reply may quote without the manuscript carrying them: the reviewers'
# own wording, or V1 values the reply contrasts against.
REPLY_ONLY = set()

WORDS_TOL = 3
GUIDED = ["SGSA", "SGGA", "SGQSA", "BASIN", "SGTS", "SGPSO", "SGDE"]
KEYS = ["family", "size", "density", "rewired"]


def uncomment(text):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines())


def flat(text):
    return re.sub(r"\s+", " ", text)


# --------------------------------------------------------------------------- data
def comparison():
    """Median S' per condition, every variant in its own column."""
    c = pd.concat([pd.read_csv(f"results/comparison_{f}.csv")
                   for f in ["BA", "ER", "LRM", "MMM"]])
    wide = c.pivot_table(index=KEYS, columns="method", values="med")
    a = ablation_cells()
    for contrast, sub in a.groupby("contrast"):
        sub = sub.set_index(KEYS)
        wide[sub.ref.iloc[0]] = sub.median_ref
    return wide


def ablation_cells():
    a = pd.read_csv("results/ablation_cells.csv")
    return a[a.statistic == "Score_min"]


def ablation_summary():
    s = pd.read_csv("results/ablation_summary.csv")
    return s[s.statistic == "Score_min"].set_index(["contrast", "family"])


def bench():
    return pd.read_csv("results/bench_summary.csv").set_index(["network", "method"])


def bench_contrast():
    return pd.read_csv("results/bench_guidance_contrast.csv").set_index(["network", "plain"])


# ------------------------------------------------------------------------- claims
def c_conditions():
    return len(comparison()) == 44


def c_sgts_lowest_guided():
    w = comparison()
    return bool((w.SGTS <= w[GUIDED].min(axis=1)).all())


def c_ts_never_worse_outside_mmm():
    a = ablation_cells()
    a = a[(a.contrast == "SGTS vs TS") & (a.family != "MMM")]
    # Direction from the paired win/loss shares, as ablation_summary counts it: a
    # lower median can sit on a significant loss (LRM n=50 d=40 rew=30).
    sig_better = (a.p_bh < 0.05) & (a.win > a.loss)
    return not sig_better.any()


def c_tabu_overall_best():
    w = comparison()
    methods = [m for m in w.columns if m != "Random"]
    return bool((w[["TS", "SGTS"]].min(axis=1) <= w[methods].min(axis=1)).all())


def c_random_worst():
    w = comparison()
    methods = [m for m in w.columns if m != "Random"]
    return bool((w.Random > w[methods].max(axis=1)).all())


def c_basin_beats_qsa_lrm():
    w = comparison().xs("LRM", level="family")
    w = w[w.index.get_level_values("rewired") > 0]
    return (w.BASIN < w.QSA).sum() > len(w) / 2


def c_ga_pso_improve_every_family():
    s = ablation_summary()
    return all(s.loc[(c, f), "cells_sig_better"] > 0 and s.loc[(c, f), "cells_sig_worse"] == 0
               for c in ["SGGA vs GA", "SGPSO vs PSO"] for f in ["BA", "ER", "LRM", "MMM"])


def c_ts_qsa_worse_ba_er():
    s = ablation_summary()
    return all(s.loc[(c, f), "cells_sig_worse"] > s.loc[(c, f), "cells"] / 2
               for c in ["SGTS vs TS", "SGQSA vs QSA"] for f in ["BA", "ER"])


def c_bench_closer():
    b = bench_contrast()
    closer = all(b.loc[(n, m), "p"] < 0.05 and b.loc[(n, m), "rank_biserial"] < 0
                 for n in ["PDZ", "NETSCIENCE"] for m in ["GA", "TS", "PSO"])
    de_further = all(b.loc[(n, "DE"), "p"] < 0.05 and b.loc[(n, "DE"), "rank_biserial"] > 0
                     for n in ["PDZ", "NETSCIENCE"])
    return closer and de_further


def c_bench_sa_marginal():
    """'Marginal' is read as: no network below 0.01, at most one below 0.05."""
    p = [bench_contrast().loc[(n, "SA"), "p"] for n in ["PDZ", "NETSCIENCE"]]
    return min(p) >= 0.01 and sum(x < 0.05 for x in p) <= 1


def c_bench_lowest_sprime():
    b = bench()
    for net in ["PDZ", "NETSCIENCE"]:
        s = b.loc[net].median_sprime
        third = s.nsmallest(3).iloc[-1]
        if not all(s[m] <= third for m in ["qsa_centrality", "GA-CG", "tabu_hybrid"]):
            return False
    return True


def c_bench_sgpso_closest():
    b = bench()
    for net in ["PDZ", "NETSCIENCE"]:
        s = b.loc[net]
        if s.median_twin_nodes_to_fix.idxmin() != "pso_centrality":
            return False
        ratio = s.median_sprime["pso_centrality"] / s.median_sprime["qsa_centrality"]
        if not 1.5 <= ratio <= 2.5:
            return False
    return True


def c_cd_mmm_group(m):
    """The quoted range must be the range of the three medians, to the digits quoted."""
    w = comparison().loc[("MMM", 100, 30, 16)]
    meds = w[["SGTS", "SGSA", "BASIN"]]
    lo, hi = m.group(1), m.group(2)
    dp = len(lo.split(".")[1])
    return (round(meds.min(), dp), round(meds.max(), dp)) == (float(lo), float(hi))


# (anchor regex in the flattened, uncommented manuscript, check). The anchor is the
# sentence's distinctive wording, so rewording a claim drops its check rather than
# silently passing it -- a dropped anchor is reported. Where the sentence quotes
# numbers, the anchor captures them and the check takes the match, so an edited
# number fails instead of dropping the anchor.
CLAIMS = [
    (r"all 44 synthetic conditions", c_conditions),
    (r"lowest median score among the guided variants", c_sgts_lowest_guided),
    (r"never significantly worse", c_ts_never_worse_outside_mmm),
    (r"guided or not, reaches the lowest scores", c_tabu_overall_best),
    (r"Random search scores above every optimization strategy in every condition", c_random_worst),
    (r"stronger than \\ac\{QSA\} on most rewired", c_basin_beats_qsa_lrm),
    (r"\\ac\{SGGA\} and \\ac\{SGPSO\} improve on every graph family and lose in no condition", c_ga_pso_improve_every_family),
    (r"worsens \\ac\{TS\} and \\ac\{QSA\} in most conditions", c_ts_qsa_worse_ba_er),
    (r"land significantly closer on both networks for \\ac\{GA\}, \\ac\{TS\} and \\ac\{PSO\}", c_bench_closer),
    (r"the difference for \\ac\{SA\} is marginal", c_bench_sa_marginal),
    (r"\\ac\{SGQSA\}, \\ac\{SGGA\} and \\ac\{SGTS\} attain the lowest", c_bench_lowest_sprime),
    (r"those of \\ac\{SGPSO\} on both networks", c_bench_sgpso_closest),
    (r"whose medians lie between \$([\d.]+)\$ and \$([\d.]+)\$", c_cd_mmm_group),
]


# ------------------------------------------------------------------------- checks
def table_rows(text):
    rows = []
    for r in re.split(r"\\\\", uncomment(text)):
        r = re.sub(r"\\new\{", "", r)
        r = re.sub(r"\\vphantom\{[^}]*\}", "", r)
        r = re.sub(r"\\(midrule|toprule|bottomrule|addlinespace\[[^]]*\]|hspace\{1em\}|hline)", "", r)
        r = flat(r).strip()
        if "&" in r and not re.search(r"caption|\\multicolumn|^(Method|Variants|\$n\$) &", r):
            rows.append(r)
    return rows


def check_tables(main, errors):
    have = set(table_rows(main))
    for name in TABLES:
        path = Path(f"tables/{name}.tex")
        if not path.exists():
            errors.append(f"tables: {path} missing")
            continue
        rows = table_rows(path.read_text())
        missing = [r for r in rows if r not in have]
        if missing:
            errors.append(f"tables: {len(missing)}/{len(rows)} rows of {path} not in the "
                          f"manuscript, first: {missing[0][:100]}")


def check_claims(main, errors):
    text = flat(uncomment(main))
    for anchor, check in CLAIMS:
        m = re.search(anchor, text)
        if not m:
            print(f"  note: claim anchor gone, check skipped: {check.__name__}")
            continue
        if not (check(m) if m.groups() else check()):
            errors.append(f"claim not supported by the CSVs: {check.__name__} "
                          f"(anchor: {anchor!r})")


def check_reply(main, letter, errors):
    text, ltext = flat(uncomment(main)), flat(uncomment(letter))
    for pat in [r"(?<![\w.])\d+\.\d+(?![\w.])", r"\d+(?:\.\d+)?\s*~?\\%"]:
        for n in sorted(set(re.findall(pat, ltext))):
            bare = re.sub(r"\s*~?\\%", "", n)
            if n in REPLY_ONLY or bare in REPLY_ONLY:
                continue
            if bare not in text:
                errors.append(f"reply number {n!r} does not appear in the manuscript")


def abstract_words(main):
    text = uncomment(main)
    start = text.index("\\abstract{") + len("\\abstract{")
    end = text.index("\\keywords")
    body = text[start:end].rstrip().rstrip("}")
    body = re.sub(r"\\\w+\{", "", body).replace("}", "")
    return len(body.split())


def check_xrefs(main, letter, errors):
    text, ltext = uncomment(main), uncomment(letter)
    bib = Path(PAPER / "references.bib").read_text()
    keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cites = {k.strip() for g in re.findall(r"\\cite[pt]?\*?(?:\[[^]]*\])?\{([^}]*)\}", text)
             for k in g.split(",")}
    for k in sorted(cites - keys):
        errors.append(f"xref: \\cite{{{k}}} has no bib entry")
    labels = re.findall(r"\\label\{([^}]*)\}", text)
    for k in sorted({k for k in labels if labels.count(k) > 1}):
        errors.append(f"xref: duplicate \\label{{{k}}}")
    labels = set(labels)
    for k in sorted(set(re.findall(r"\\(?:ref|eqref|autoref)\{([^}]*)\}", text)) - labels):
        errors.append(f"xref: manuscript \\ref{{{k}}} has no label")
    for k in sorted({r[2:] for r in re.findall(r"\\ref\{(M-[^}]*)\}", ltext)} - labels):
        errors.append(f"xref: reply \\ref{{M-{k}}} has no label in the manuscript")
    stated = re.search(r"shortened to\s+(\d+)", ltext)
    if stated:
        n, said = abstract_words(main), int(stated.group(1))
        if abs(n - said) > WORDS_TOL:
            errors.append(f"reply says the abstract has {said} words, it has {n}")


def main():
    main_tex, letter = MAIN.read_text(), LETTER.read_text()
    errors = []
    check_tables(main_tex, errors)
    check_claims(main_tex, errors)
    check_reply(main_tex, letter, errors)
    check_xrefs(main_tex, letter, errors)
    if errors:
        print("Paper number check FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print(f"Paper number check OK ({len(TABLES)} tables, {len(CLAIMS)} claims, reply "
          f"numbers in manuscript, xrefs resolve, abstract {abstract_words(main_tex)} words)")


if __name__ == "__main__":
    main()
