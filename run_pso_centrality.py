#!/usr/bin/env python3
"""Run centrality-guided particle swarm optimisation (SGPSO) on the test graphs.

All the work -- graph enumeration, restarts, parallelism, result writing and the
shared command-line options -- lives in ``src.utils.run_method``. Keeping the
entry points this thin is what guarantees that a guided run and its unguided
counterpart get identical defaults, which the earlier independent copies did not:
the unguided PSO runner defaulted to 150x the guided one's iteration budget.
"""

import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.pso.pso_centrality import optimize_multiple_runs  # noqa: E402
from src.utils.run_method import main  # noqa: E402

if __name__ == "__main__":
    main(
        algorithm="pso_centrality",
        optimize=optimize_multiple_runs,
        param_method="pso_centrality",
        guided=True,
    )
