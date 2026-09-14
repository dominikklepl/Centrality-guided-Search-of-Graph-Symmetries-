#!/usr/bin/env python3
"""Run the guided-bandit QSA arm (SGQSA-A) on the test graphs.

Sets the arm switch and re-enters ``run_qsa``, for the reason given in
``run_qsa_centrality.py``: the three arms must differ in the guidance and its
allocation, and in nothing else -- same restart loop, same Hungarian rounding,
same best-of-k rule on S', same skip logic.

The restarts the bandit spends comparing arms are the restarts the other two arms
get, not extra ones: ``run_qsa`` passes ``budget = runs * max_iter`` into
``hybrid_qsa``, which asserts it.

    python run_qsa_hybrid.py --all
"""

import os
import sys

os.environ["SYM_QSA_VARIANT"] = "hybrid"

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import run_qsa  # noqa: E402

if __name__ == "__main__":
    run_qsa.main()
