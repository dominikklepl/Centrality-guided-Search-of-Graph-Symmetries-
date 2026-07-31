#!/usr/bin/env python3
"""Collect the best trial from a multi-process Optuna study and write it out.

When a hyperparameter search is spread over many worker processes sharing a
journal file, no single worker sees the finished study. This script attaches to
the completed study read-only and writes ``best_params.pkl`` /
``search_info.json`` / ``README.md`` exactly as a single-process run would.

    python scripts/hyperopt_finalize.py basin --metric sprime \\
        --storage runs/optuna/basin_sprime.journal
"""

import os
import sys

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_SCRIPTS_DIR)
# parse_args() falls back to src.utils.cluster.available_cores() whenever
# --graph-workers is left at its default of 0, so the project root has to be
# importable too -- scripts/ alone is not enough when this is run from a shell
# rather than from one of the hyperopt_*.py entry points.
sys.path.append(os.path.dirname(_SCRIPTS_DIR))

import hyperopt_common as hc  # noqa: E402


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit(
            "usage: hyperopt_finalize.py METHOD --storage PATH [--metric s|sprime]"
        )

    method = sys.argv[1]
    # parse_args reads sys.argv, so hand it the remaining flags
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    cfg = hc.parse_args(method)

    if cfg.storage is None:
        sys.exit("--storage is required: there is nothing to attach to otherwise")

    study = hc.build_study(cfg)
    complete = [t for t in study.trials if t.state.name == "COMPLETE"]
    print(f"{len(study.trials)} trials in study, {len(complete)} complete")
    if not complete:
        sys.exit("no completed trials -- refusing to write best_params.pkl")

    hc.save_best(cfg, study, notes=f"Finalised from `{cfg.storage}`.")


if __name__ == "__main__":
    main()
