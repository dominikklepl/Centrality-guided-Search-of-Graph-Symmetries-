#!/usr/bin/env python3
"""Run the centrality-guided BASIN arm (SGBASIN) on the test graphs.

Sets the arm switch and re-enters ``run_basin``, the same delegation
``run_qsa_centrality`` uses: SGBASIN must differ from BASIN in the guidance term
and in nothing else, so the restart schedule, the three-way rounding and the skip
logic stay shared code rather than two files that happen to agree today.

    python run_basin_centrality.py --all
"""

import os
import sys

os.environ["SYM_BASIN_VARIANT"] = "sgbasin"

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import run_basin  # noqa: E402

if __name__ == "__main__":
    run_basin.main()
