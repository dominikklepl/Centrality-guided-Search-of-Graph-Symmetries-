#!/usr/bin/env python3
"""Is the guidance actually on, or has the tuner switched it off?

Every guided arm has an "off" corner of its own search space, reachable without
leaving the bounds: SGTS's candidate_fraction -> 1 scans the full neighbourhood
and bias_strength -> 0 reorders nothing, SGPSO/SGDE's centrality_weight -> 0
zeroes the guidance term. A search that converges there has run the ablation and
found nothing, but it reports as a tuned guided arm -- which is what the first
SGTS search did (candidate_fraction 0.998, then tying plain TS on 73% of test
graphs). The failure is invisible in S' alone, so it is checked directly.

For each guidance knob this prints the value at the incumbent, and the mean over
the best decile against the mean over all feasible trials. The comparison is the
informative half: a knob whose top-decile mean sits at the "off" end while the
overall mean does not is a tuner actively walking towards off.

    python scripts/guidance_status.py                    # the console report
    python scripts/guidance_status.py --csv results/guidance_status.csv \
        --tex tables/guidance_status.tex                 # the supplementary table

The journals are pulled from the cluster into `runs/optuna/`, so both artifacts
are written here; both are regenerable and neither is ever hand-edited. They are
method-adaptive -- an arm joins the table when its journal appears, so SGPSO and
SGGA need no edit here. SGBASIN is excluded by default (`--exclude`): its guided
form is an experiment rather than a reported arm, and the search walked its
weight towards off. Pass `--exclude ""` to keep every arm.
"""
import argparse
import csv
import glob
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "scripts"))

import hyperopt_common as hc  # noqa: E402

# knob -> (which end is inert, human note). "hi" means the knob's own upper
# bound switches the guidance off, "lo" its lower bound.
#
# The division constants are inert at the TOP, not the bottom, which is the
# opposite of the intuition their name invites. The similarity matrix is
# M[i,j] = (|c_i - c_j| + beta)^-1, so beta -> its ceiling sends every entry to
# 1/beta: a uniform matrix, biasing nothing. beta -> 0 is maximally peaked, i.e.
# guidance at its strongest. A search drifting to the top of that range has
# turned the guidance off just as surely as one sending a weight to zero.
OFF = {
    "candidate_fraction": ("hi", "-> 1.0: full neighbourhood scanned, mask inert"),
    "bias_strength": ("lo", "-> 0.0: no reordering of scanned moves"),
    "centrality_weight": ("lo", "-> 0.0: guidance term contributes nothing"),
    "beta": ("hi", "-> ceiling: similarity matrix flat, biases nothing"),
    "division_constant": ("hi", "-> ceiling: similarity matrix flat, biases nothing"),
    "centrality_division_constant": ("hi", "-> ceiling: similarity matrix flat"),
    "centrality_type": (None, "which measure guides"),
    # Neither blend mode is an "off" corner -- "all" cycles the four measures
    # across the restarts and "mixture" blends them into one matrix, and both
    # guide. Reported for the distribution alone, hence no inert end.
    "guidance_blend": (None, "best-of-four across restarts, or one weighted mix"),
    # The mixture weights, conditional on guidance_blend == "mixture". Free and
    # unnormalised, so a single one at its floor says nothing on its own; what
    # is worth seeing is whether the search concentrated on one measure.
    "w_eigenvector": (None, "mixture weight (unnormalised)"),
    "w_betweenness": (None, "mixture weight (unnormalised)"),
    "w_degree": (None, "mixture weight (unnormalised)"),
    "w_clustering": (None, "mixture weight (unnormalised)"),
}

# Journals whose study searches a guidance space. `centrality` catches every
# `*_centrality_*` arm, including `qsa_centrality`; `sgts` is the tabu arm's own
# name. BASIN is deliberately absent: its guided form is settled by the bounded
# sweep in `scripts/basin_guidance_ab.py`, not by a tuned search, and its `beta`
# (bounds 1..200) is an unrelated parameter that this filter would otherwise
# read as a guidance knob gone flat.
GUIDED = ("centrality", "sgts")

#: Journal stem -> the label the paper uses. Anything unlisted keeps its stem, so
#: an arm whose journal appears later still reaches the table -- it is named, not
#: dropped.
ARM_LABEL = {
    "sa_centrality": "SGSA",
    "qsa_centrality": "SGQSA",
    "tabu_centrality": "SGTS",
    "de_centrality": "SGDE",
    "pso_centrality": "SGPSO",
    "ga_cg": "SGGA",
    "basin_centrality": "SGBASIN",
}

#: Knobs the supplementary table carries. The four mixture weights are searched
#: unnormalised and are only interpretable as shares, which the console report
#: prints and the table would only make look precise.
TABLE_KNOBS = ("centrality_weight", "bias_strength", "candidate_fraction",
               "beta", "division_constant", "centrality_division_constant")


def arm_label(journal_stem):
    """`sa_centrality_sprime_graph` -> `SGSA`, unknown stems unchanged."""
    for suffix in ("_sprime_graph", "_sprime_pairs", "_s_graph", "_s_pairs"):
        if journal_stem.endswith(suffix):
            journal_stem = journal_stem[: -len(suffix)]
            break
    return ARM_LABEL.get(journal_stem, journal_stem)


def report(path, rows=None):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    name = os.path.basename(path).replace(".journal", "")
    if not any(g in name for g in GUIDED):
        return
    storage = hc.build_storage(path)
    summaries = optuna.get_all_study_summaries(storage=storage)
    if not summaries:
        return
    study = optuna.load_study(study_name=summaries[0].study_name, storage=storage)

    complete = [t for t in study.trials
                if t.state.name == "COMPLETE" and t.value is not None]
    feasible = [t for t in complete if hc.is_feasible(t)]
    knobs = sorted({k for t in complete for k in t.params if k in OFF})
    if not knobs:
        return  # unguided arm

    best, _ = hc.best_feasible_trial(study)
    # Best decile of the feasible trials, floored at 3 so the mean means
    # something on a search that has only just started.
    ranked = sorted(feasible, key=lambda t: t.value)
    top = ranked[:max(3, len(ranked) // 10)]

    print(f"\n=== {name}   {len(feasible)} feasible of {len(complete)} complete"
          f"   incumbent #{best.number} S'={best.value:.5f}")
    for k in knobs:
        off, note = OFF[k]
        at_best = best.params.get(k)
        vals = [t.params[k] for t in feasible if k in t.params]
        tops = [t.params[k] for t in top if k in t.params]
        if not vals:
            continue
        if isinstance(vals[0], str):
            from collections import Counter
            print(f"  {k:30s} best={at_best}  top10%={Counter(tops).most_common(3)}")
            record(rows, name, best, feasible, complete, k, at_best,
                   note=note, choices=sorted(set(vals)))
            continue
        m_all, m_top = sum(vals) / len(vals), (sum(tops) / len(tops)) if tops else float("nan")
        if at_best is None:
            # A conditional knob the incumbent never sampled -- the mixture
            # weights when the incumbent chose "all". Still worth its means, and
            # an "off corner" verdict on a knob the winner did not use would be
            # meaningless, so it is reported without one.
            print(f"  {k:30s} best=not sampled  top10%_mean={m_top:.4g}  "
                  f"all_mean={m_all:.4g}")
            continue
        flag, corner_flag, drift, dist = "", False, "", None
        if off is not None and at_best is not None:
            dist = inert_distance(at_best, best.distributions.get(k), off, vals)
            drift = ("off" if (m_top - m_all) * (1 if off == "hi" else -1) > 0
                     else "on")
            # Within 10% of the searched range of the inert end: effectively off.
            if dist <= 0.10:
                corner_flag = True
                flag = "  <-- AT THE OFF CORNER"
            # Which way the good trials are pulling. This is the informative
            # half: a knob whose top decile sits nearer the inert end than the
            # field does is a tuner walking towards off, even from mid-range.
            elif drift == "off":
                flag = "  (top decile drifting towards off)"
            else:
                flag = "  (top decile drifting towards on)"
        print(f"  {k:30s} best={at_best:.4g}  top10%_mean={m_top:.4g}  "
              f"all_mean={m_all:.4g}  off={off}{flag}")
        print(f"  {'':30s} {note}")
        record(rows, name, best, feasible, complete, k, at_best,
               note=note, top_mean=m_top, all_mean=m_all, off_end=off,
               at_off_corner=corner_flag, drift=drift, inert_dist=dist)

    blend_report(feasible)


def inert_distance(value, dist, off_end, observed):
    """Where the adopted value sits between the knob's inert and live bounds.

    0 is the inert end, 1 the live one. Measured against the **declared** bounds,
    which is what the table prints -- an earlier version used the observed span,
    so a knob the sampler had only explored in a narrow band read as "at the
    inert end" while the printed range said otherwise. And measured in the knob's
    own scale: `centrality_weight` is searched log-uniform over [0.01, 5], where
    0.056 is a quarter of the way up and 10% of the *linear* span would call
    everything below 0.51 inert.
    """
    import math

    lo, hi = getattr(dist, "low", None), getattr(dist, "high", None)
    if lo is None or hi is None:
        lo, hi = min(observed), max(observed)
    if getattr(dist, "log", False) and lo > 0:
        value, lo, hi = math.log(value), math.log(lo), math.log(hi)
    span = (hi - lo) or 1.0
    corner = hi if off_end == "hi" else lo
    return min(1.0, abs(value - corner) / span)


def record(rows, journal, best, feasible, complete, knob, at_best, note="",
           top_mean=None, all_mean=None, off_end=None, at_off_corner=False,
           drift="", choices=None, inert_dist=None):
    """One long-format row per (arm, knob), the source of truth for the table.

    Long rather than wide because the knob sets are ragged and stay ragged: SGSA
    has no strength knob at all (its guidance has no off switch -- the similarity
    matrix always steers the move sampler, and only `division_constant` sets how
    peaked it is), SGTS has two channels and the population arms one. A wide
    table would need a column per knob and a hole per arm.

    The declared bounds come from the trial's own distribution, not from the
    tuning script, so the range in the table is the range that was searched even
    if the script is later edited.
    """
    if rows is None:
        return
    dist = best.distributions.get(knob)
    rows.append({
        "arm": arm_label(journal),
        "journal": journal,
        "trials_complete": len(complete),
        "trials_feasible": len(feasible),
        "incumbent_trial": best.number,
        "incumbent_sprime": round(best.value, 6),
        "knob": knob,
        "adopted": at_best,
        "low": getattr(dist, "low", None),
        "high": getattr(dist, "high", None),
        "log_scale": getattr(dist, "log", None),
        "choices": "|".join(choices) if choices else None,
        "top_decile_mean": None if top_mean is None else round(top_mean, 6),
        "all_trials_mean": None if all_mean is None else round(all_mean, 6),
        "inert_end": off_end,
        # 0 = at the inert end of the searched range, 1 = at the live end.
        "inert_distance": None if inert_dist is None else round(inert_dist, 4),
        "at_off_corner": at_off_corner,
        "drift": drift,
        "note": note,
    })


def blend_report(feasible):
    """Which blend mode the search is actually finding its good trials in.

    The top-decile counter above says what the incumbent chose; it cannot say
    whether the other mode was tried and lost or barely tried at all. TPE
    allocates trials to the mode it already likes, so a 13/13 top decile on a
    mode holding 80% of the trials is weaker evidence than the same count on a
    mode holding 30%. Both counts are printed, with the best and median S' each
    mode reached.

    The mixture weights are then renormalised to sum to one before averaging.
    They are searched unnormalised, so the raw values carry an arbitrary scale
    per trial and their raw mean answers "how large were the numbers", not
    "which measure was preferred".
    """
    from statistics import median

    modes = sorted({t.params["guidance_blend"] for t in feasible
                    if "guidance_blend" in t.params})
    if len(modes) < 1:
        return
    print(f"  {'blend mode':30s} " + "  ".join(
        f"{m}: n={sum(1 for t in feasible if t.params.get('guidance_blend') == m)}"
        for m in modes))
    for m in modes:
        vals = [t.value for t in feasible if t.params.get("guidance_blend") == m]
        if vals:
            print(f"  {'':30s}   {m:8s} best={min(vals):.5f} "
                  f"median={median(vals):.5f}")

    mix = [t for t in feasible if t.params.get("guidance_blend") == "mixture"]
    if not mix:
        return
    keys = [k for k in OFF if k.startswith("w_")]
    ranked = sorted(mix, key=lambda t: t.value)
    top = ranked[:max(3, len(ranked) // 10)]
    for label, group in (("top", top), ("all", mix)):
        shares = {k: 0.0 for k in keys}
        for t in group:
            raw = {k: t.params.get(k, 0.0) for k in keys}
            total = sum(raw.values())
            if total <= 0:
                continue
            for k in keys:
                shares[k] += raw[k] / total / len(group)
        print(f"  {'normalised share (' + label + ')':30s} " + "  ".join(
            f"{k[2:]}={shares[k]:.3f}" for k in keys))


#: How each knob enters its method, in the units the table reports. Written here
#: rather than in the caption so the units cannot drift away from the numbers.
UNITS = {
    "centrality_weight": "weight of the guidance term, relative to the objective",
    "bias_strength": "shift of the move ranking, in SD of the candidate $S'$",
    "candidate_fraction": "share of the swap neighbourhood scanned",
    "beta": "similarity denominator: $M_{ij}=(|c_i-c_j|+\\beta)^{-1}$",
    "division_constant": "similarity denominator, as $\\beta$ above",
    "centrality_division_constant": "similarity denominator, as $\\beta$ above",
}

TEX_HEAD = r"""% Generated by scripts/guidance_status.py -- do not edit.
% Regenerate after any tuning search finishes; the arm set is read off the
% journals, so a new arm joins by appearing rather than by an edit here.
\begin{tabular}{llrrrrr}
\toprule
Arm & Guidance parameter & Range & Adopted & Best decile & All trials
 & From inert \\
\midrule
"""

TEX_FOOT = "\\bottomrule\n\\end{tabular}\n"


def fmt(x):
    if x is None:
        return "--"
    return f"{x:.4g}"


def write_tex(rows, path):
    """One block per arm, one line per guidance knob it searched.

    Numbers only: no cell is marked up, and the verdict columns the console
    report prints (the inert-corner flag, the direction the best decile pulls)
    stay out of the table. `From inert` already places every adopted value in
    its own searched range, and the best-decile and all-trials means are printed
    side by side, so the reader draws the comparison rather than being handed
    it. The CSV keeps the derived flags for anyone who wants them.
    """
    body = []
    for arm in sorted({r["arm"] for r in rows}):
        block = [r for r in rows if r["arm"] == arm and r["knob"] in TABLE_KNOBS]
        if not block:
            continue
        meta = block[0]
        head = (f"\\multicolumn{{7}}{{l}}{{\\textit{{{arm}}} "
                f"({meta['trials_feasible']} feasible of "
                f"{meta['trials_complete']} trials, incumbent "
                f"$S'={meta['incumbent_sprime']:.5f}$)}} \\\\")
        body.append(head)
        for r in sorted(block, key=lambda r: r["knob"]):
            body.append(
                f"  & {r['knob'].replace('_', chr(92) + '_')} "
                f"& [{fmt(r['low'])}, {fmt(r['high'])}] & {fmt(r['adopted'])} "
                f"& {fmt(r['top_decile_mean'])} & {fmt(r['all_trials_mean'])} "
                f"& {fmt(r['inert_distance'])} \\\\")
        body.append("\\midrule")
    if body and body[-1] == "\\midrule":
        body.pop()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        fh.write(TEX_HEAD + "\n".join(body) + "\n" + TEX_FOOT)
    print(f"\nwrote {path}")


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/optuna")
    ap.add_argument("--csv", help="write the long-format record here")
    ap.add_argument("--tex", help="write the supplementary table fragment here")
    ap.add_argument("--exclude", default="basin",
                    help="comma-separated journal substrings to skip "
                         "(default: basin; pass an empty string to keep all)")
    cfg = ap.parse_args()
    skip = [s for s in cfg.exclude.split(",") if s]
    rows = []
    for p in sorted(glob.glob(os.path.join(cfg.dir, "*.journal"))):
        if any(s in os.path.basename(p) for s in skip):
            continue
        try:
            report(p, rows)
        except Exception as exc:
            print(f"{os.path.basename(p)}: unreadable ({exc})")
    if not rows:
        print("\nno guided arm found -- nothing written")
        return
    if cfg.csv:
        write_csv(rows, cfg.csv)
    if cfg.tex:
        write_tex(rows, cfg.tex)


if __name__ == "__main__":
    main()
