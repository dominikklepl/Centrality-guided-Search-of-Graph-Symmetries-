"""The AAL90 node ordering of the SC pickles is interleaved, and it is measured.

Why this is a test rather than a comment
----------------------------------------
Every hemispheric number in the paper -- ``homologue_rate``, the Cayley distance
to pi_LR, the whole "TS rediscovers the hemispheric mapping" claim -- is computed
against ``homotopic_permutation()``, which assumes **interleaved** order: node
``2k`` is a left region and ``2k+1`` its right homologue. Pidnebesna et al.
(arXiv:2312.08042), by four of this paper's authors and on this same 88-subject
dataset, use **block** order instead: the first 45 nodes are the left hemisphere.

The two conventions produce different permutations on the same matrices, and
nothing in the pipeline fails if the wrong one is used -- the metrics simply
become meaningless while continuing to look like numbers. So the convention is
verified from the connectivity itself: under the correct convention pi_LR must be
a far better approximate symmetry than chance, and under the wrong one it must be
indistinguishable from chance.

The test reads the released pickles, which are untracked (``data/`` is not in
git), so it skips rather than fails where they are absent.
"""

import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.aal90_labels import AAL90_LABELS, hemisphere, homotopic_permutation
from src.utils.objective import symmetry_metrics

SC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "data", "real", "graphs", "SC")
# The sparsest rung, which is the one Pidnebesna et al. report and therefore the
# one where a reader is most likely to try to reconcile the two orderings.
SC_FILE = os.path.join(SC_DIR, "SC_nNodes90_density5.p")

needs_sc = pytest.mark.skipif(not os.path.exists(SC_FILE),
                              reason=f"{SC_FILE} not present (data/ is untracked)")


def perm_matrix(perm):
    n = len(perm)
    P = np.zeros((n, n))
    P[np.arange(n), perm] = 1.0
    return P


def block_permutation(n=90):
    """pi_LR under the *other* convention: first half left, second half right."""
    half = n // 2
    return [i + half if i < half else i - half for i in range(n)]


def mean_sprime(graphs, perm):
    P = perm_matrix(perm)
    return float(np.mean([symmetry_metrics(A, P)["S_prime"] for A in graphs]))


@pytest.fixture(scope="module")
def sc_graphs():
    with open(SC_FILE, "rb") as fh:
        return list(pickle.load(fh).values())


def test_homotopic_permutation_is_an_involution_derangement():
    """The two properties every metric in hemispheric_alignment.py relies on."""
    perm = homotopic_permutation(90)
    assert sorted(perm) == list(range(90))
    assert all(perm[perm[i]] == i for i in range(90))     # involution
    assert all(perm[i] != i for i in range(90))           # no fixed points
    # ...so its S' denominator is the full n(n-1), which is why pi_LR is
    # comparable across both fixed-point arms without adjustment.


def test_labels_agree_with_the_index_parity():
    """The label list and hemisphere() must encode the same convention."""
    for i, label in enumerate(AAL90_LABELS):
        assert label.endswith("_" + hemisphere(i)), (i, label)
    # Consecutive pairs are the same region, differing only in the suffix.
    for i in range(0, 90, 2):
        assert AAL90_LABELS[i][:-2] == AAL90_LABELS[i + 1][:-2]


@needs_sc
def test_interleaved_beats_block_and_chance(sc_graphs):
    """The measurement that fixes the convention.

    Interleaved pi_LR must be far better than chance; block pi_LR must not be
    distinguishable from it. Measured on the 88 subjects at 5% density: ~0.026
    interleaved, ~0.084 block, ~0.095 for a random derangement. The thresholds
    below are loose because the point is the ordering of the three, not the
    values -- a convention flip moves them by a factor of three, not by 10%.
    """
    rng = np.random.default_rng(0)
    n = 90

    interleaved = mean_sprime(sc_graphs, homotopic_permutation(n))
    block = mean_sprime(sc_graphs, block_permutation(n))
    chance = float(np.mean([
        mean_sprime(sc_graphs, list(rng.permutation(n))) for _ in range(5)]))

    assert interleaved < 0.5 * chance, (interleaved, chance)
    # The block map is a random-looking derangement on these files: it must NOT
    # look like a symmetry. Kept as a two-sided check so the test still fires if
    # the pickles are ever re-released in block order -- in that case this
    # assertion fails and every alignment number in the paper is wrong.
    assert block > 0.7 * chance, (block, chance)
    assert interleaved < 0.5 * block, (interleaved, block)


@needs_sc
def test_recovery_claim_uses_the_same_reference_as_the_scorer(sc_graphs):
    """hemispheric_alignment.py's reference is exactly this permutation.

    Guards against the reference drifting into the scorer as a literal or a
    per-dataset variant: the FC set carries the identical parcellation, so one
    definition has to serve both.
    """
    sys.path.insert(0, os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import hemispheric_alignment as ha

    assert ha.homotopic_permutation(90) == homotopic_permutation(90)
