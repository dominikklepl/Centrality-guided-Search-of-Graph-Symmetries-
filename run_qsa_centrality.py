#!/usr/bin/env python3
"""Run the centrality-guided QSA arm (SGQSA) on the test graphs.

Sets the arm switch and re-enters ``run_qsa``. Delegating rather than copying is
the point: SGQSA must differ from QSA in the guidance and in nothing else, so the
restart loop, the Hungarian rounding, the best-of-k rule on S' and the skip logic
are shared code, not two files that happen to agree today.

    python run_qsa_centrality.py --all
"""

import os
import sys

os.environ["SYM_QSA_VARIANT"] = "sgqsa"

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import run_qsa  # noqa: E402

if __name__ == "__main__":
    run_qsa.main()
