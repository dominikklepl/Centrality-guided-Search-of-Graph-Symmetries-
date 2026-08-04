import os
import pickle
import sys
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))

# The one admissibility rule, shared with every other method and with the
# tuning-time constraint; see src/utils/objective.COLLAPSE_FRACTION.
from src.utils.objective import max_fixed_points as _shared_max_fixed_points  # noqa: E402

LARGE_NUMBER = 1000000

# Read once at import: max_fixed_points is called once per fitness evaluation,
# i.e. millions of times per run, so this cannot touch the environment per call.
_MFP_OVERRIDE = os.environ.get("SYM_GA_MFP", "")
_MFP_OVERRIDE = int(_MFP_OVERRIDE) if _MFP_OVERRIDE.lstrip("-").isdigit() else None

# Sensitivity knobs for the two halves of the guided objective. Both default to
# the published behaviour and are read once at import, for the same reason as
# SYM_GA_MFP above and by the same mechanism -- the islands model starts its
# workers with spawn/forkserver, which re-import this module and inherit the
# environment, so an env var reaches every worker where a constructor argument
# would have to be threaded through islands() and every run_genetic*.py.
#
# SYM_GA_GUIDANCE_WEIGHT replaces the hardcoded 10 on the centrality term.
#
# SYM_GA_MISMATCH_NORM selects how the mismatch count enters the objective:
#   "published" -- mdiff / n * (n-1) / 2, i.e. (mdiff/n)(n-1)/2 ~ mdiff/2, which
#                  is what the submitted code computes. Note this is *not*
#                  mdiff / (n(n-1)/2): the expression has no parentheses around
#                  the denominator, so it does not normalise by the pair count.
#   "pairs"     -- mdiff / (n(n-1)/2), the per-pair normalisation the expression
#                  reads as if it intended.
# The choice is invisible to a within-graph ranking of the mismatch term alone
# (it is a positive constant factor), but it sets the *relative* weight of
# mismatch against guidance, and that ratio is strongly size-dependent: measured
# over random permutations, the centrality term is 17.2% of the objective at
# n=20, 4.5% at n=50 and 1.8% at n=100 under "published". Sweeping these two is
# how the GA/SGGA sensitivity analysis stands in for the hyperparameter search
# that the method is far too slow to admit.
_GUIDANCE_WEIGHT = os.environ.get("SYM_GA_GUIDANCE_WEIGHT", "")
try:
    _GUIDANCE_WEIGHT = float(_GUIDANCE_WEIGHT)
except ValueError:
    _GUIDANCE_WEIGHT = 10.0

_MISMATCH_NORM = os.environ.get("SYM_GA_MISMATCH_NORM", "published")
if _MISMATCH_NORM not in ("published", "pairs"):
    raise ValueError(
        f"SYM_GA_MISMATCH_NORM must be 'published' or 'pairs', got {_MISMATCH_NORM!r}"
    )


def max_fixed_points(n):
    """Largest number of fixed points a candidate may have.

    ``COLLAPSE_FRACTION * n`` -- a candidate fixing more than a quarter of the
    nodes is rejected outright rather than penalised smoothly. The submitted
    code hard-coded ``n / 2`` here; deferring to the shared constant is what
    keeps the GA family under the same admissibility rule as every other method
    after that constant was lowered to 0.25 on 2026-08-04. It is deliberately
    *not* the S' normalisation: the GA family optimises the raw mismatch count
    and refuses degenerate solutions, in the same way BASIN and QSA optimise
    relaxations of the raw score with their own fixed-point handling.

    The point of routing both variants through one function is that GA and SGGA
    demonstrably share the bound, so "GA vs SGGA" isolates the guidance. They
    already did in V1 -- both fitnesses carried an identical ``fix_points > n/2``
    test -- and this keeps that checkable in one place instead of two.

    ``SYM_GA_MFP`` overrides the bound for both variants -- set it to 0 to
    restrict the search to derangements. Overriding via the environment rather
    than a lambda is deliberate: the islands model starts its workers with the
    forkserver method, which has to pickle whatever it is handed.
    """
    return _shared_max_fixed_points(n) if _MFP_OVERRIDE is None else _MFP_OVERRIDE

def calculate_centralities(A):
    #https://stackoverflow.com/questions/75290487/bonacich-centrality-in-python
    centrality = np.dot(A,A)
    row_sum = np.sum(centrality, axis=1)
    total_of_row = sum(row_sum)
    row_sum_normalized = row_sum * 1/total_of_row
    return row_sum_normalized

def calculate_centralities2(A):
    g = nx.from_numpy_array(A)
    return np.array([x for x in nx.betweenness_centrality(g).values()])

def calculate_degree_centrality(A):
    g = nx.from_numpy_array(A)
    return np.array([x for x in nx.degree_centrality(g).values()])

class Fitness:
    def __init__(self, filename, sim):
        
        with open(filename, "rb") as f:
            source = pickle.load(f)

        self.matrix = source[sim]        
        #        self.matrix = np.loadtxt(filename, delimiter=",").astype(int)

        self.vertices = calculate_degree_centrality(self.matrix)
        self.centralities = calculate_centralities(self.matrix)
        self.centralities2 = calculate_centralities2(self.matrix) # betweeness centrality

        # Reused by every evaluate() call rather than rebuilt there: evaluate is
        # the innermost loop of the whole method, called millions of times per
        # graph.
        self._identity = np.arange(self.matrix.shape[0])
        self._inverse = np.empty(self.matrix.shape[0], dtype=int)


    def evaluate(self, individual):
        """ Returns fitness value.
        This is in fact tuple of three values:
        1. minus fitness including vertices info (centralities)
        2. number of fixed points
        3. minus fitness (difference of two matrices only)
        """
        permutation = individual

        n, _ = self.matrix.shape

        identity = self._identity
        fix_points =  (permutation == identity).sum()
        if fix_points > max_fixed_points(n):
            return -LARGE_NUMBER, LARGE_NUMBER, -LARGE_NUMBER


        bitmap = permutation != identity
        same_vertices = n*(
            np.abs(self.centralities[permutation[bitmap]] - self.centralities[bitmap]).sum() +
            np.abs(self.centralities2[permutation[bitmap]] - self.centralities2[bitmap]).sum() +
            np.abs(self.vertices[permutation[bitmap]] - self.vertices[bitmap]).sum()
        )/(3*bitmap.sum())
        
        # matrix2[permutation[i], permutation[j]] = matrix[i, j], i.e. P A P^T
        # with P[permutation[i], i] = 1, which is A indexed by the inverse
        # permutation on both axes. The loop this replaces walked every nonzero
        # in Python and rescanned the matrix for them on every call; indexing is
        # ~28x faster and bit-identical here, since every graph in data/ is 0/1
        # and the loop's assignment of a flat 1 therefore loses nothing.
        inverse = self._inverse
        inverse[permutation] = identity
        matrix2 = self.matrix[np.ix_(inverse, inverse)]

        mdiff = np.absolute((self.matrix - matrix2)).sum()
        # Written out rather than branched per call: see _MISMATCH_NORM. The
        # "published" arm is the submitted expression, character for character.
        if _MISMATCH_NORM == "published":
            mismatch = mdiff / n*(n-1)/2
        else:
            mismatch = mdiff / (n*(n-1)/2)
        return (
            - mismatch - _GUIDANCE_WEIGHT*same_vertices,
            fix_points,
            - mdiff
        )
