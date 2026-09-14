"""The exact-automorphism machinery, checked against cases whose answer is known.

The benchmark networks' whole value is that their ground truth is verifiable, so the
code that computes it may not be taken on trust. Three kinds of check:

* graphs whose |Aut| is known in closed form (K_n, C_n, a path, a star),
* a planted twin pair, which must land in a non-trivial orbit,
* an MMM at ``pert=0``, whose group must *contain* the planted half-swap.

Plus the internal consistency the real script relies on: the O(m) edge-set test and
the literal ``A == P A P^T`` must agree, and the twin construction must be a genuine
lower bound on the BLISS order.
"""

import math
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data.modular_mirror import sample_modular_mirror  # noqa: E402
from src.utils.automorphisms import (  # noqa: E402
    automorphism_data,
    is_automorphism,
    is_automorphism_dense,
    lower_bound_from_twins,
    orbits_from_generators,
)

pytest.importorskip("igraph", reason="python-igraph provides the exact |Aut|")


def matrix(G):
    n = G.number_of_nodes()
    G = nx.convert_node_labels_to_integers(G, ordering="sorted")
    return nx.to_numpy_array(G, nodelist=range(n))


# |Aut| in closed form: K_n is n!, C_n is the dihedral group 2n, a path is 2,
# a star K_{1,k} is k!.
CLOSED_FORM = [
    (nx.complete_graph(6), math.factorial(6)),
    (nx.cycle_graph(9), 2 * 9),
    (nx.path_graph(7), 2),
    (nx.star_graph(5), math.factorial(5)),
    (nx.complete_bipartite_graph(3, 3), math.factorial(3) ** 2 * 2),
]


@pytest.mark.parametrize("G,order", CLOSED_FORM)
def test_order_matches_closed_form(G, order):
    assert automorphism_data(matrix(G))["order"] == order


def test_planted_twin_pair_is_found():
    """Duplicate a node in an asymmetric graph: the pair must form an orbit."""
    rng = np.random.default_rng(0)
    while True:
        G = nx.gnp_random_graph(12, 0.35, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G) and automorphism_data(matrix(G))["order"] == 1:
            break
    twin = 12
    G.add_node(twin)
    for nb in list(G[0]):
        G.add_edge(twin, nb)          # false twin of node 0: N(twin) == N(0)

    A = matrix(G)
    data = automorphism_data(A)
    assert data["order"] == 2, "one false twin pair in an otherwise rigid graph gives |Aut| = 2"
    assert data["orbits"][0] == data["orbits"][twin]
    assert data["n_nontrivial_orbits"] == 1
    assert data["orbit_sizes"] == [2]

    # The swap itself, checked both ways -- this is the permutation the paper would
    # report as "an exact automorphism found".
    perm = np.arange(A.shape[0])
    perm[[0, twin]] = [twin, 0]
    assert is_automorphism(A, perm)
    assert is_automorphism_dense(A, perm)
    # And its fixed-point count is why these networks run the uncapped arm only.
    n = A.shape[0]
    assert int((perm == np.arange(n)).sum()) == n - 2 > 0.25 * n


def test_mmm_pert0_group_contains_the_half_swap():
    A, half_swap = sample_modular_mirror(40, perturbations=0, seed=7)
    assert is_automorphism(A, half_swap)
    assert is_automorphism_dense(A, half_swap)

    data = automorphism_data(A)
    # The half-swap is a derangement, so every node moves: it can only live in this
    # group if no node is in a trivial orbit.
    assert data["order"] % 2 == 0
    labels = data["orbits"]
    assert all(labels[i] == labels[half_swap[i]] for i in range(A.shape[0]))


def test_edge_set_and_dense_tests_agree_including_on_non_automorphisms():
    A, half_swap = sample_modular_mirror(30, perturbations=6, seed=3)
    rng = np.random.default_rng(11)
    for _ in range(20):
        perm = rng.permutation(A.shape[0])
        assert is_automorphism(A, perm) == is_automorphism_dense(A, perm)
    # pert=6 breaks the planted symmetry, so the half-swap must now fail both.
    assert not is_automorphism(A, half_swap)
    assert not is_automorphism_dense(A, half_swap)


def test_twin_bound_is_a_lower_bound_not_an_estimate():
    for G, order in CLOSED_FORM:
        A = matrix(G)
        log2_lb, _ = lower_bound_from_twins(A)
        assert log2_lb <= math.log2(order) + 1e-9


def test_orbits_from_generators_needs_no_enumeration():
    """Two disjoint transpositions generate a group of order 4 with two orbits."""
    n = 6
    gens = [np.array([1, 0, 2, 3, 4, 5]), np.array([0, 1, 3, 2, 4, 5])]
    labels = orbits_from_generators(n, gens)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert len({labels[0], labels[2], labels[4], labels[5]}) == 4
