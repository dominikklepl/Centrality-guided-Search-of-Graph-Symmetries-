"""The delta table must be exact -- a silent error here is invisible downstream.

Everything is integer-valued, so every comparison below is an equality with no
tolerance.
"""

import networkx as nx
import numpy as np
import pytest

from src.tabu import delta as dt


def graphs():
    rng = np.random.default_rng(0)
    out = []
    for n in (10, 20, 50):
        out.append(("ER", n, nx.to_numpy_array(
            nx.gnp_random_graph(n, 0.15, seed=int(rng.integers(1 << 30))), dtype=int)))
        out.append(("BA", n, nx.to_numpy_array(
            nx.barabasi_albert_graph(n, 3, seed=int(rng.integers(1 << 30))), dtype=int)))
    return out


def brute_delta(A, sigma):
    """delta[u,v] by recomputing D for every swap. O(n^4), reference only."""
    n = len(sigma)
    base = dt.cost(A, sigma)
    out = np.zeros((n, n), dtype=np.int64)
    for u in range(n):
        for v in range(u + 1, n):
            t = list(sigma)
            t[u], t[v] = t[v], t[u]
            out[u, v] = out[v, u] = dt.cost(A, t) - base
    return out


@pytest.mark.parametrize("kind,n,A", graphs())
def test_build_delta_matches_brute_force(kind, n, A):
    rng = np.random.default_rng(n)
    for _ in range(3):
        sigma = rng.permutation(n)
        assert np.array_equal(dt.build_delta(A, sigma), brute_delta(A, sigma))


@pytest.mark.parametrize("kind,n,A", graphs())
def test_incremental_update_survives_200_moves(kind, n, A):
    rng = np.random.default_rng(1000 + n)
    A = np.asarray(A, dtype=np.int64)
    sigma = list(rng.permutation(n))
    Ap = dt.permuted(A, sigma).copy()
    delta = dt.build_delta(A, sigma)
    D = dt.cost(A, sigma)

    for step in range(200):
        r, s = rng.choice(n, size=2, replace=False)
        D += dt.apply_swap(delta, A, Ap, sigma, int(r), int(s))

        assert D == dt.cost(A, sigma), f"running D drifted at step {step}"
        assert np.array_equal(Ap, dt.permuted(A, sigma)), f"Ap drifted at step {step}"
        assert np.array_equal(delta, dt.build_delta(A, sigma)), (
            f"delta drifted at step {step}")

    # a swap undone restores the cost exactly
    r, s = 0, 1
    before = dt.cost(A, sigma)
    dt.apply_swap(delta, A, Ap, sigma, r, s)
    dt.apply_swap(delta, A, Ap, sigma, r, s)
    assert dt.cost(A, sigma) == before


@pytest.mark.parametrize("kind,n,A", graphs())
def test_delta_is_symmetric_with_zero_diagonal(kind, n, A):
    sigma = np.random.default_rng(7).permutation(n)
    d = dt.build_delta(A, sigma)
    assert np.array_equal(d, d.T)
    assert np.all(np.diag(d) == 0)


def test_identity_permutation_has_zero_cost():
    A = nx.to_numpy_array(nx.barabasi_albert_graph(30, 3, seed=5), dtype=int)
    assert dt.cost(A, list(range(30))) == 0
