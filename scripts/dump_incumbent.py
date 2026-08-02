#!/usr/bin/env python3
"""Pickle the incumbent of a still-running search, so it can be used now.

``save_best`` only writes ``best_params.pkl`` after ``study.optimize`` returns,
which means a configuration is unusable until its 500 trials are finished. Some
questions do not need the final answer -- the BASIN guidance sweep
(``scripts/basin_guidance_ab.py``) asks whether guidance moves BASIN at all, and
the best configuration found so far is a fair fixed point for that, while the
archived V1 configuration is not: it was tuned under the collapsed fixed-point
penalty, so a sweep on top of it would measure guidance against a broken
baseline.

The trial number goes in the output path by default, because the incumbent moves:
a file named after the trial it came from cannot be mistaken later for the
adopted configuration.

    python scripts/dump_incumbent.py runs/optuna/basin_sprime_graph.journal
"""
import argparse
import os
import pickle
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "scripts"))

import hyperopt_common as hc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("journal", help="path to the study's journal file")
    ap.add_argument("--out", help="output pickle; default names it after the trial")
    ap.add_argument("--out-dir", default="hyperparameters/incumbent")
    cfg = ap.parse_args()

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = hc.build_storage(cfg.journal)
    summaries = optuna.get_all_study_summaries(storage=storage)
    if not summaries:
        raise SystemExit(f"no study in {cfg.journal}")
    study = optuna.load_study(study_name=summaries[0].study_name, storage=storage)

    best, _ = hc.best_feasible_trial(study)
    # The resolved configuration, not `best.params`: the gated parameters the
    # winning trial never sampled are missing from the latter, which is the hole
    # `save_best` closes the same way.
    params = best.user_attrs.get("resolved_params")
    if params is None:
        raise SystemExit(
            f"trial #{best.number} carries no resolved_params; the search "
            "predates that user attribute")

    stem = os.path.basename(cfg.journal).replace(".journal", "")
    out = cfg.out or os.path.join(
        cfg.out_dir, f"{stem}_trial{best.number}.pkl")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(params, fh)

    n_complete = sum(1 for t in study.trials if t.state.name == "COMPLETE")
    print(f"{stem}: incumbent #{best.number} S'={best.value:.5f} "
          f"of {n_complete} complete trials")
    print(f"  {params}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
