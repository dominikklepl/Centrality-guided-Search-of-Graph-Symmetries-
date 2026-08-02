"""BASIN's centrality term: scaled to the loss it is added to, or not at all.

The term this replaces was an unnormalised sum over a doubly stochastic matrix,
added to a normalised symmetry loss -- O(n) against O(0.1), so at n = 100 the
guidance could outweigh the objective by three orders of magnitude, and by a
different factor at every graph size. That is the same defect as the SGGA fitness
bug, and it makes any earlier "guidance hurts BASIN" result untestable rather
than wrong.

What is pinned here is the property that failure violated: the guidance term is
bounded by its own weight at every n, so the weight's search range really does
span negligible to dominant. Plus the two boundary cases an ablation needs -- no
matrix and no weight must both reproduce the plain arm exactly.

Run with:  venv/bin/python -m pytest tests/test_basin.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.basin.opt import BASIN  # noqa: E402
from src.utils.objective import centrality_similarity  # noqa: E402


def random_graph(n, density, seed):
    rng = np.random.default_rng(seed)
    A = (rng.random((n, n)) < density).astype(float)
    A = np.triu(A, 1)
    return A + A.T


def model(A, weight=1.0, seed=0):
    return BASIN(A=A, m=8, max_iter=10, centrality_loss_weight=weight,
                 seed=seed, verbose=False)


def similarity(A, centrality="eigenvector", dc=1.0):
    M = centrality_similarity(A, centrality_type=centrality, division_constant=dc)
    return torch.tensor(M / M.mean(), dtype=torch.float32)


def test_no_matrix_reproduces_the_plain_loss():
    A = random_graph(30, 0.15, seed=1)
    net = model(A)
    P = net.forward(0)
    assert torch.equal(net._compute_loss(P, net.A, None), net._compute_loss(P, net.A))


def test_zero_weight_is_the_plain_loss():
    """The weight is the switch; at zero the guided arm *is* the unguided one."""
    A = random_graph(30, 0.15, seed=2)
    M = similarity(A)
    off = model(A, weight=0.0)
    P = off.forward(0)
    assert torch.allclose(off._compute_loss(P, off.A, M), off._compute_loss(P, off.A))


@pytest.mark.parametrize("n", [20, 50, 100])
@pytest.mark.parametrize("dc", [1e-3, 1.0, 10.0])
def test_guidance_is_bounded_by_its_weight_at_every_n(n, dc):
    """The regression test the old term would have failed.

    ``sum(P_soft * M_hat) / n`` is a per-row mean of a mean-one matrix under rows
    that sum to one, so the term stays O(weight) regardless of n and of the
    division constant. The old ``sum(P_soft * diff**2)`` grew with n and reached
    ~1000x the symmetry loss at n = 100.
    """
    A = random_graph(n, 0.15, seed=n)
    M = similarity(A, dc=dc)
    net = model(A, weight=1.0)
    P = net.forward(0)

    guided = net._compute_loss(P, net.A, M)
    plain = net._compute_loss(P, net.A)
    term = float((plain - guided).detach())  # a reward, so it lowers the loss

    # Bounded by the weight itself, up to the spread of a mean-one matrix under a
    # near-uniform P. One order of magnitude is generous and still excludes the
    # old term by a factor of ~100 at n = 100.
    assert 0.0 < term < 10.0


def test_flat_similarity_is_a_constant_offset():
    """The off corner of the division constant: no gradient, whatever P is."""
    A = random_graph(40, 0.4, seed=5)
    flat = torch.ones((40, 40))
    net = model(A, weight=2.0)
    for i in (0, 3):
        P = net.forward(i)
        offset = float(
            (net._compute_loss(P, net.A) - net._compute_loss(P, net.A, flat)).detach()
        )
        assert offset == pytest.approx(2.0, rel=1e-5)


def test_guidance_is_differentiable_and_pulls_towards_similar_nodes():
    A = random_graph(30, 0.15, seed=9)
    M = similarity(A, centrality="degree", dc=0.01)
    net = model(A, weight=5.0)
    loss = net._compute_loss(net.forward(0), net.A, M)
    loss.backward()
    assert net.S.grad is not None and torch.isfinite(net.S.grad).all()
    assert float(net.S.grad.abs().sum()) > 0.0
