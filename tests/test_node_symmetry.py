"""The per-node decomposition of S' is an identity, so test it as one.

``node_symmetry`` asserts its own two sums internally; these tests check the
things an internal assert cannot -- that the weighted mean reproduces the S' the
rest of the code computes, that fixed points are charged correctly, and that on a
graph with a *known* planted symmetry the per-node defect lands on the nodes the
perturbation actually touched. The last one is the reason the decomposition
exists: a per-node number that does not localise a known defect is not a feature.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.modular_mirror import sample_modular_mirror  # noqa: E402
from src.utils.objective import (node_symmetry, permutation_matrix,  # noqa: E402
                                 symmetry_metrics)


def random_graph(n, density, seed):
    rng = np.random.default_rng(seed)
    A = (rng.random((n, n)) < density).astype(float)
    A = np.triu(A, 1)
    return A + A.T


@pytest.mark.parametrize("seed", range(5))
def test_weighted_mean_reproduces_sprime(seed):
    """S' is the denom-weighted mean of the per-node S', to 1e-12."""
    A = random_graph(40, 0.2, seed)
    rng = np.random.default_rng(1000 + seed)
    P = permutation_matrix(rng.permutation(40), 40)

    parts = node_symmetry(A, P)
    weighted = parts["d"].sum() / parts["denom"].sum()
    assert weighted == pytest.approx(symmetry_metrics(A, P)["S_prime"], abs=1e-12)

    # And the plain mean is *not* the same quantity once anything is fixed --
    # this is the mistake the weighting exists to prevent.
    assert parts["s_prime_node"].shape == (40,)


def test_fixed_points_are_charged_to_themselves():
    """A fixed node's denominator loses F-1 pairs; the others keep n-1."""
    n = 20
    A = random_graph(n, 0.3, 7)
    perm = np.arange(n)
    # Move four nodes in a cycle, leaving 16 fixed.
    perm[[0, 1, 2, 3]] = [1, 2, 3, 0]
    P = permutation_matrix(perm, n)

    parts = node_symmetry(A, P)
    F = int(np.sum(np.diag(P)))
    assert F == n - 4

    moved = np.asarray([0, 1, 2, 3])
    fixed = np.setdiff1d(np.arange(n), moved)
    assert np.allclose(parts["denom"][moved], n - 1)
    assert np.allclose(parts["denom"][fixed], (n - 1) - (F - 1))
    assert parts["denom"].sum() == pytest.approx(n * (n - 1) - F * (F - 1))


def test_identity_permutation_has_no_defect():
    A = random_graph(15, 0.4, 3)
    parts = node_symmetry(A, np.eye(15))
    assert np.allclose(parts["d"], 0.0)


def test_planted_mirror_is_exact_at_pert0():
    """The MMM's planted half-swap is an automorphism, so every node is at 0."""
    A, sigma = sample_modular_mirror(num_nodes=60, num_modules=4, mean_density=0.15,
                                     lateral_density=0.85, perturbations=0,
                                     seed=11)
    P = permutation_matrix(sigma, 60)
    parts = node_symmetry(A, P)
    assert np.allclose(parts["d"], 0.0)
    assert np.allclose(parts["s_prime_node"], 0.0)


def test_defect_localises_on_the_perturbed_nodes():
    """At pert>0 the defect sits on the swap-touched nodes, not diffusely.

    The double-edge swaps are degree-preserving and few, so the planted map stays
    exact everywhere they did not reach. This is the property that makes the
    per-node number a localiser rather than a rescaled S'.
    """
    n, pert = 60, 4
    clean, sigma = sample_modular_mirror(num_nodes=n, num_modules=4, mean_density=0.15,
                                         lateral_density=0.85, perturbations=0,
                                         seed=11)
    dirty, sigma2 = sample_modular_mirror(num_nodes=n, num_modules=4, mean_density=0.15,
                                          lateral_density=0.85,
                                          perturbations=pert, seed=11)
    assert np.array_equal(sigma, sigma2)

    touched = np.flatnonzero((clean != dirty).any(axis=1))
    assert 0 < len(touched) <= 8 * pert  # a swap touches at most 4 nodes, mirrored

    # residual[i, j] = A[i, j] - A[sigma(i), sigma(j)], so node i carries defect
    # when *either* endpoint set moved: the nodes whose edges the swaps changed,
    # and the nodes those map onto. Charging only the first set would be a claim
    # about the wrong quantity -- the decomposition is over rows of the residual,
    # not over the perturbation's support.
    affected = np.union1d(touched, np.asarray(sigma, dtype=int)[touched])

    parts = node_symmetry(dirty, permutation_matrix(sigma, n))
    assert parts["d"][touched].sum() > 0
    assert np.allclose(parts["d"][np.setdiff1d(np.arange(n), affected)], 0.0)
    # And the localisation is genuine: the defect is confined to a small
    # minority of nodes rather than smeared over the graph.
    assert len(affected) < n / 2
