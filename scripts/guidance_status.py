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

    python scripts/guidance_status.py
"""
import argparse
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


def report(path):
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
        flag = ""
        if off is not None and at_best is not None:
            lo, hi = min(vals), max(vals)
            span = (hi - lo) or 1.0
            corner = hi if off == "hi" else lo
            # Within 10% of the observed span of the inert end: effectively off.
            if abs(at_best - corner) <= 0.10 * span:
                flag = "  <-- AT THE OFF CORNER"
            # Which way the good trials are pulling. This is the informative
            # half: a knob whose top decile sits nearer the inert end than the
            # field does is a tuner walking towards off, even from mid-range.
            elif (m_top - m_all) * (1 if off == "hi" else -1) > 0:
                flag = "  (top decile drifting towards off)"
            else:
                flag = "  (top decile drifting towards on)"
        print(f"  {k:30s} best={at_best:.4g}  top10%_mean={m_top:.4g}  "
              f"all_mean={m_all:.4g}  off={off}{flag}")
        print(f"  {'':30s} {note}")

    blend_report(feasible)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/optuna")
    cfg = ap.parse_args()
    for p in sorted(glob.glob(os.path.join(cfg.dir, "*.journal"))):
        try:
            report(p)
        except Exception as exc:
            print(f"{os.path.basename(p)}: unreadable ({exc})")


if __name__ == "__main__":
    main()
