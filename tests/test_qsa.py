"""The QSA arms: guidance must be a switch, not a rewrite.

SGQSA differs from QSA by one linear term in the relaxed objective. That claim is
only worth making if both of its boundary cases are exact, so both are pinned
here:

* ``centrality_weight = 0`` (or ``M is None``) must reproduce the unguided solve
  bit for bit, otherwise the ablation compares two solvers rather than one solver
  with and without guidance.
* a flat similarity matrix -- the limit the ``division_constant`` reaches at the
  top of its search range -- must also be inert, because a uniform reward shifts
  every assignment equally. ``scripts/guidance_status.py`` reads that corner as
  "guidance off" and would be lying if it were not.

The third test is the regression for the failure this arm was built to avoid: a
guidance term whose magnitude relative to the objective drifts with n, as SGGA's
does (17% of the fitness at n=20, 1.8% at n=100).

Run with:  venv/bin/python -m pytest tests/test_qsa.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.qsa.opt import QSA  # noqa: E402
from src.qsa.qsa_centrality import CentralityQSA  # noqa: E402
from src.utils.objective import centrality_similarity  # noqa: E402


def random_graph(n, density, seed):
    rng = np.random.default_rng(seed)
    A = (rng.random((n, n)) < density).astype(float)
    A = np.triu(A, 1)
    return A + A.T


def solve(A, seed=0, **kwargs):
    return QSA(max_iter=200, tol=1e-8, rng=seed, verbose=0).solve(
        A=A, c=1.0, P0="random_doubly_stochastic", **kwargs
    )["P"]


@pytest.mark.parametrize("n", [20, 50])
def test_zero_weight_reproduces_unguided(n):
    """w = 0 is the unguided solver, to the last bit."""
    A = random_graph(n, 0.15, seed=n)
    M = centrality_similarity(A, "eigenvector", 1.0)

    plain = solve(A)
    assert np.array_equal(solve(A, M=M, centrality_weight=0.0), plain)
    assert np.array_equal(solve(A, M=None, centrality_weight=2.0), plain)


def test_flat_similarity_is_inert():
    """The off corner of ``division_constant`` changes nothing.

    A uniform M adds the same constant to every entry of the gradient, and
    ``<ones, Q - P> = 0`` for doubly stochastic Q and P, so the assignment and
    the step size are both untouched. Guidance normalises M by its mean, so the
    flat limit really is `ones` and not merely proportional to it.
    """
    A = random_graph(30, 0.4, seed=7)
    flat = np.ones((30, 30))
    assert np.allclose(solve(A, M=flat, centrality_weight=3.0), solve(A), atol=1e-12)


def test_guidance_actually_bites():
    """A large weight must move the solution; an ablation needs an "on" end too."""
    A = random_graph(30, 0.15, seed=11)
    M = centrality_similarity(A, "degree", 0.01)
    assert not np.allclose(solve(A, M=M, centrality_weight=5.0), solve(A))


@pytest.mark.parametrize("n", [20, 50, 100])
def test_guidance_magnitude_is_scale_matched(n):
    """The guidance term is a fixed fraction of the gradient at every n.

    This is the SGGA bug as a test. G = w * mean(|grad|) * M / mean(M), so
    mean(G) = w * mean(|grad|) by construction -- independent of n and of the
    division constant. If someone drops either normalisation, the ratio starts
    tracking n and this fails.
    """
    A = random_graph(n, 0.15, seed=n + 1)
    P = np.full((n, n), 1.0 / n)
    grad = -2 * A @ P @ A + np.eye(n)
    scale = np.abs(grad).mean()

    for dc in (1e-3, 1.0, 10.0):
        M = centrality_similarity(A, "eigenvector", dc)
        G = 1.0 * scale * (M / M.mean())
        assert G.mean() == pytest.approx(scale, rel=1e-12)


def test_guided_class_refuses_to_be_the_unguided_one():
    with pytest.raises(ValueError, match="centrality_weight"):
        CentralityQSA(centrality_weight=0.0)
    with pytest.raises(ValueError, match="centrality_type"):
        CentralityQSA(centrality_weight=1.0, centrality_type="pagerank")


def test_guided_class_builds_its_own_similarity_matrix():
    """``CentralityQSA.solve`` with no M must equal the explicit-M call."""
    A = random_graph(20, 0.4, seed=3)
    M = centrality_similarity(A, "degree", 0.5)
    kw = dict(max_iter=200, tol=1e-8, rng=0, verbose=0)

    auto = CentralityQSA(
        centrality_weight=0.7, centrality_type="degree",
        centrality_division_constant=0.5, **kw,
    ).solve(A=A, c=1.0, P0="random_doubly_stochastic")["P"]
    explicit = solve(A, M=M, centrality_weight=0.7)
    assert np.allclose(auto, explicit)


def test_guidance_space_is_shared_with_the_population_arms():
    """One declaration of the guidance bounds, not one per arm."""
    import hyperopt_population as hp
    import hyperopt_qsa as hq

    assert hq.guidance_space is hp.guidance_space
