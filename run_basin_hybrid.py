#!/usr/bin/env python3
"""Run the guided-bandit BASIN arm (SGBASIN-A) on the test graphs.

Sets the arm switch and re-enters ``run_basin``, for the reason given in
``run_basin_centrality.py``: the three arms must differ in the guidance and its
allocation, and in nothing else -- same restart schedule, same three-way
rounding, same skip logic.

``run_basin`` passes ``budget = runs * max_iter`` into ``hybrid_basin``, which
asserts it, so the restarts spent comparing arms are the plain arm's restarts and
not extra ones.

    python run_basin_hybrid.py --all
"""

import os
import sys

os.environ["SYM_BASIN_VARIANT"] = "hybrid"

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import run_basin  # noqa: E402

if __name__ == "__main__":
    run_basin.main()
