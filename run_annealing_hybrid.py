#!/usr/bin/env python3
"""Run the guided-bandit annealing arm (SGSA-A) on the test graphs.

Sets the arm switch and re-enters ``run_annealing_centrality``, the delegation
``run_qsa_hybrid`` and ``run_basin_hybrid`` use: the three annealing arms must
differ in the guidance and its allocation and in nothing else, so the recorded
restart loop, the S recomputation and the skip logic stay shared code.

The runner passes ``budget = runs * steps`` into ``hybrid_annealing``, which
asserts it, so the restarts spent comparing arms are SGSA's restarts and not
extra ones.

    python run_annealing_hybrid.py --all
"""

import os
import sys

os.environ["SYM_SA_VARIANT"] = "hybrid"

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import run_annealing_centrality  # noqa: E402

if __name__ == "__main__":
    run_annealing_centrality.main()
