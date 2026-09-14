"""`SYM_GUIDANCE_CONTROL`: what a guided arm's guidance is allowed to know.

The ablation the guided arms need is not "turn the tuned strength down". Every
guided arm's strength is on its own scale and a value that looks negligible can
still decide the search (SGQSA's does: at a barycentre init an arbitrarily small
linear term picks which vertex Frank-Wolfe takes first). What is not open to
interpretation is degrading the *information* while holding the code path, the
restart count, the budget and the random stream fixed.

The four arms are the ones `src/tabu/tabu_centrality.py` already defines, and
they must mean the same thing in every family that adopts them:

  real        the measures as published
  shuffled    the same values on the wrong nodes -- identical marginal
              distribution, identical matrix, only the node-structure
              association destroyed. A permutation, not a fresh draw, so the
              control cannot be dismissed as a scale mismatch.
  uniform     every node equally central *and* every fixed-point-specific
              mechanism off, so the arm is genuinely inert while still spending
              the guided arm's restarts and random draws.
  uniform_fp  as `uniform`, but the fixed-point mechanism kept. The gap between
              the two is the part of the guidance that is not centrality at all.

`uniform_fp` exists because the tabu smoke run showed mean F/n 0.065 under
`uniform` against 0.015 under `real`: a three-arm design would have credited
fixed-point repulsion to centrality.
"""

import hashlib
import os

import numpy as np

GUIDANCE_CONTROLS = ("real", "shuffled", "uniform", "uniform_fp")
GUIDANCE_CONTROL = os.environ.get("SYM_GUIDANCE_CONTROL", "real").lower() or "real"
if GUIDANCE_CONTROL not in GUIDANCE_CONTROLS:
    raise SystemExit(
        f"SYM_GUIDANCE_CONTROL must be one of {GUIDANCE_CONTROLS}, "
        f"got {GUIDANCE_CONTROL!r}"
    )

#: True when the arm should keep whatever fixed-point-specific mechanism its
#: family has (a masked diagonal for tabu/QSA/PSO/DE, the move-level exclusion
#: for SA). Only the fully-off arm drops it.
KEEP_FIXED_POINT_MECHANISM = GUIDANCE_CONTROL != "uniform"


def shuffle_seed(A, centrality_type):
    """A seed that is a function of the graph and the measure, and nothing else.

    The guidance must stay a function of the graph alone -- `guidance_matrices`
    caches one matrix per measure and hands it to every restart that asks -- so a
    per-call random shuffle would make the control's restarts differ from the
    real arm's in more than the information. Seeding per measure keeps the four
    shuffles independent, so the control does not accidentally preserve the
    correlation between the measures.
    """
    digest = hashlib.sha256(np.ascontiguousarray(A, dtype=np.float64).tobytes())
    digest.update(centrality_type.encode())
    return int.from_bytes(digest.digest()[:8], "little")


def degrade(values, A, centrality_type):
    """Apply the active control to one measure's centrality vector."""
    values = np.asarray(values, dtype=float)
    if GUIDANCE_CONTROL == "shuffled":
        rng = np.random.default_rng(shuffle_seed(A, centrality_type))
        return values[rng.permutation(values.size)]
    if GUIDANCE_CONTROL in ("uniform", "uniform_fp"):
        # Zeros, not the mean: only the differences are read, so any constant
        # gives the same matrix.
        return np.zeros_like(values)
    return values
