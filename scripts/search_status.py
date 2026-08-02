#!/usr/bin/env python3
"""Progress and feasibility of the running V2 searches, one line per arm.

The quantity that matters here is not the best value -- a collapsing
configuration has a spuriously *low* S' -- but whether the best trial is
feasible under docs/selection_protocol.md section 3. A search whose incumbent is
infeasible is heading for the salvage path of section 5, and the sooner that is
visible the better.

    python scripts/search_status.py
    python scripts/search_status.py --dir runs/optuna --pattern '*_sprime_graph'
"""
import argparse
import glob
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "scripts"))

import hyperopt_common as hc  # noqa: E402


def summarise(path, target):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    name = os.path.basename(path).replace(".journal", "")
    storage = hc.build_storage(path)
    summaries = optuna.get_all_study_summaries(storage=storage)
    if not summaries:
        return f"{name:34s}  (no study)"
    study = optuna.load_study(study_name=summaries[0].study_name, storage=storage)

    trials = study.trials
    complete = [t for t in trials if t.state.name == "COMPLETE"]
    pruned = [t for t in trials if t.state.name == "PRUNED"]
    failed = [t for t in trials if t.state.name == "FAIL"]
    done = len(complete) + len(pruned) + len(failed)
    feasible = [t for t in complete if hc.is_feasible(t)]

    if complete:
        best, is_feas = hc.best_feasible_trial(study)
        # n_collapsed is recorded per trial; -1 means the search predates it.
        collapsed = hc.n_collapsed_of(best)
        mark = "ok " if is_feas else "SALVAGE"
        best_txt = (f"best {best.value:.5f} (#{best.number}, {mark}"
                    f"{'' if is_feas else f', {collapsed} collapsed'})")
        worst = max((hc.violation_of(t) for t in complete), default=0.0)
    else:
        best_txt, worst = "best --", 0.0

    return (f"{name:34s}  {done:3d}/{target}  "
            f"C{len(complete):3d} P{len(pruned):3d} F{len(failed):2d}  "
            f"feasible {len(feasible):3d}/{len(complete):3d}  "
            f"maxviol {worst:.3f}  {best_txt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/optuna")
    ap.add_argument("--pattern", default="*")
    ap.add_argument("--target", type=int, default=500)
    cfg = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(cfg.dir, cfg.pattern + ".journal")))
    if not paths:
        print(f"no journals matching {cfg.pattern!r} under {cfg.dir}")
        return 1
    for p in paths:
        try:
            print(summarise(p, cfg.target))
        except Exception as exc:  # a live journal can be mid-append
            print(f"{os.path.basename(p):34s}  (unreadable: {exc})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
