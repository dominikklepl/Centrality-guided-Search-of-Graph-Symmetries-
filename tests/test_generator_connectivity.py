"""The connectivity guarantee of the V2 generator, and its minimal-churn seeding.

Two properties matter and they pull against each other. Every graph must be
connected, and every graph that was *already* connected must keep its exact
bytes -- otherwise the filter silently invalidates the 92% of results that had
nothing wrong with them.
"""

import sys
from pathlib import Path

import networkx as nx
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.path.append(str(Path(__file__).resolve().parents[1] / "scripts"))

from generate_graphs import (  # noqa: E402
    derive_seed,
    sample_connected,
    sample_one,
)

# The two tightest cells, where rejection actually fires. ER n=20 d=0.15 sits on
# the connectivity threshold ln(20)/20 = 0.1498; LRM n=50 d=0.15 is an ER(25,
# 0.15) base against ln(25)/25 = 0.129.
TIGHT_CELLS = [
    ("ER", 20, 0.15, None),
    ("LRM_ER_rewired", 50, 0.15, 0),
    ("LRM_ER_rewired", 50, 0.15, 3),
    ("LRM_ER_rewired", 50, 0.40, 3),
]


@pytest.mark.parametrize("family,n,d,rew", TIGHT_CELLS)
def test_every_sample_is_connected(family, n, d, rew):
    for i in range(40):
        G, _ = sample_connected("test", family, n, d, rew, i)
        assert nx.is_connected(G), f"{family} n={n} d={d} rew={rew} sample {i}"
        assert G.number_of_nodes() == n


def test_rejection_actually_fires_on_the_tightest_cell():
    """Guards against a filter that silently never runs."""
    attempts = [sample_connected("test", "ER", 20, 0.15, None, i)[1]
                for i in range(40)]
    assert sum(a > 0 for a in attempts) > 0


def test_attempt_zero_reproduces_the_v3_seed():
    """Minimal churn: an accepted graph must keep the seed it had under v3."""
    key = ("test", "BA", 100, 40, 0, 7)
    assert derive_seed(*key, attempt=0) == derive_seed(*key)


def test_attempts_give_distinct_seeds():
    key = ("test", "ER", 20, 15, 0, 3)
    seeds = [derive_seed(*key, attempt=a) for a in range(12)]
    assert len(set(seeds)) == len(seeds)


@pytest.mark.parametrize("family,n,d,rew", [
    ("BA", 50, 0.15, None),
    ("ER", 100, 0.40, None),
    ("LRM_ER_rewired", 100, 0.40, 1),
])
def test_untouched_cells_are_byte_identical_to_the_unfiltered_draw(family, n, d, rew):
    """Cells that were already connected must not have moved at all."""
    for i in range(20):
        seed = derive_seed("test", family, n, int(round(d * 100)),
                           rew if rew is not None else 0, i)
        unfiltered = sample_one(family, n, d, rew, seed)
        assert nx.is_connected(unfiltered), "cell chosen as already-connected"

        filtered, attempts = sample_connected("test", family, n, d, rew, i)
        assert attempts == 0
        assert nx.utils.graphs_equal(filtered, unfiltered)


def test_half_swap_is_still_an_automorphism_of_every_unrewired_lrm():
    """The filter must not touch the symmetry the LRM is built around.

    ``sigma(i) = i + n/2`` maps each half onto the other and each lateral edge
    onto itself, so it is an exact automorphism whether or not the lateral layer
    fired. Conditioning on connectivity therefore removes only the free symmetry
    of isolated nodes, never the designed one.
    """
    import numpy as np

    for i in range(25):
        G, _ = sample_connected("test", "LRM_ER_rewired", 50, 0.15, 0, i)
        A = nx.to_numpy_array(G)
        n = A.shape[0]
        perm = np.array([(j + n // 2) % n for j in range(n)])
        P = np.eye(n)[perm]
        assert np.array_equal(A, P @ A @ P.T)
