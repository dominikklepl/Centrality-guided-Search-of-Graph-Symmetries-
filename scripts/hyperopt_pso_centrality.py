#!/usr/bin/env python3
"""Hyperparameter search for pso_centrality.

The search space, the fixed iteration budget and the Optuna plumbing live in
``scripts/hyperopt_population.py``, shared with the other population methods so
that a guided arm and its unguided counterpart are tuned under identical
conditions. See that module's docstring for why the budget is not tuned.
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.pso.pso_centrality import optimize_multiple_runs  # noqa: E402

import hyperopt_population as hp  # noqa: E402

if __name__ == "__main__":
    hp.run(
        method="pso_centrality",
        family="pso",
        optimize=optimize_multiple_runs,
        guided=True,
    )
