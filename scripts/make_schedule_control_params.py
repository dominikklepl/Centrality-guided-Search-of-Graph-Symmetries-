#!/usr/bin/env python3
"""Write the parameter set for the TS *schedule control*.

SGTS-A beats plain TS on the MMM and loses to it on BA n=100, but the two arms
were tuned independently and so differ in three things at once: the restart
split (12 x 10000 against 4 x 30000), the taboo tenure, and the bandit's own
exploration. Equal total iterations does not make those interchangeable -- a
taboo search is still improving at 30000 iterations on BA, so 12 short restarts
should lose there even if the selector picks `plain` every time.

The control isolates the selector: plain `robust_tabu` given SGTS-A's schedule
and SGTS-A's tenure, so the *only* remaining difference is that it never
switches arms. Read against the reported arms it splits the two accounts:

    control ~= SGTS-A on BA   -> the BA deficit is the schedule, not the arm choice
    control ~= TS      on BA   -> the selector really is picking badly there
    control ~= SGTS-A on MMM  -> the MMM win is the schedule, and the headline is wrong
    control ~= TS      on MMM  -> the MMM win is the guidance, as claimed

Run it as:

    SOLUTIONS_DIR=solutions_schedctl SYM_PARAMS_SUFFIX=_schedctl \\
        python run_tabu.py --all --graph-type BA

kept out of `solutions_v2/` because it is a control, not a reported arm.
"""

import os
import pickle
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

SOURCE = os.path.join(PROJECT_ROOT, "hyperparameters/tabu_hybrid_hyperopt/best_params.pkl")
DEST_DIR = os.path.join(PROJECT_ROOT, "hyperparameters/tabu_hyperopt_schedctl")

# Everything `robust_tabu` reads. Deliberately copied from the hybrid rather than
# from plain TS: the point is to hold the schedule fixed and drop only the arm
# switching, so any key the two arms share must take the hybrid's value.
CARRIED = ("runs", "iterations", "tenure_lo_ratio", "tenure_span", "seed",
           "patience", "max_fixed_points")


def main():
    with open(SOURCE, "rb") as f:
        hybrid = pickle.load(f)

    params = {k: hybrid[k] for k in CARRIED if k in hybrid}
    # No `arms`, `policy`, `r0_frac`, `beta`, `centrality_type` or `weights`:
    # run_tabu.search ignores them, and carrying them would suggest this run is
    # guided when the whole point is that it is not.
    missing = [k for k in ("runs", "iterations", "tenure_lo_ratio") if k not in params]
    if missing:
        raise SystemExit(f"hybrid pickle is missing {missing}; cannot build the control")

    os.makedirs(DEST_DIR, exist_ok=True)
    dest = os.path.join(DEST_DIR, "best_params.pkl")
    with open(dest, "wb") as f:
        pickle.dump(params, f)

    print(f"wrote {dest}")
    print(f"  {params}")
    print(f"  budget: {params['runs']} x {params['iterations']} = "
          f"{params['runs'] * int(params['iterations'])} iterations, "
          f"which must equal the reported TS and SGTS-A budget of 120000")


if __name__ == "__main__":
    main()
