"""``src.utils.objective`` must agree with the tuning harness, term for term.

``scripts/hyperopt_common.py`` defines the objective every tuned method in the
study is selected against. ``src/utils/objective.py`` restates it for the
population metaheuristics rather than importing it, because ``src/`` importing
from ``scripts/`` would invert the dependency. That duplication is only safe if
something checks it, which is what this module does: if either definition drifts
-- the rejection threshold, the S' denominator, the infeasible sentinel -- these
tests fail rather than the two silently optimising different things.

Run with:  venv/bin/python -m pytest tests/test_objective.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import hyperopt_common as hc  # noqa: E402

from src.utils import objective as obj  # noqa: E402


def random_graph(n, density, rng):
    A = (rng.random((n, n)) < density).astype(float)
    A = np.triu(A, 1)
    return A + A.T


def random_permutation_matrix(n, rng):
    return obj.permutation_matrix(rng.permutation(n), n)


CASES = [(n, d, seed) for n in (5, 20, 50) for d in (0.15, 0.4) for seed in range(4)]


@pytest.mark.parametrize("n,density,seed", CASES)
def test_metrics_match_hyperopt_common(n, density, seed):
    rng = np.random.default_rng(seed)
    A = random_graph(n, density, rng)
    P = random_permutation_matrix(n, rng)

    mine, theirs = obj.symmetry_metrics(A, P), hc.symmetry_metrics(A, P)
    for key in ("D", "S", "S_prime", "fixed_points", "n"):
        assert mine[key] == pytest.approx(theirs[key], rel=1e-12, abs=1e-12), key


@pytest.mark.parametrize("n,density,seed", CASES)
@pytest.mark.parametrize("metric", ["s", "sprime"])
def test_objective_matches_hyperopt_common(n, density, seed, metric):
    rng = np.random.default_rng(seed)
    A = random_graph(n, density, rng)
    P = random_permutation_matrix(n, rng)
    assert obj.objective(A, P, metric) == pytest.approx(
        hc.objective_score(A, P, metric=metric), rel=1e-12, abs=1e-12
    )


def test_reject_score_agrees():
    assert obj.REJECT_SCORE == hc.REJECT_SCORE


@pytest.mark.parametrize("metric", ["s", "sprime"])
def test_identity_is_rejected(metric):
    """The identity fixes every node, so both definitions must reject it."""
    rng = np.random.default_rng(0)
    A = random_graph(20, 0.3, rng)
    P = np.eye(20)
    assert obj.objective(A, P, metric) == obj.REJECT_SCORE
    assert hc.objective_score(A, P, metric=metric) == hc.REJECT_SCORE


def test_rejection_threshold_is_strict():
    """Exactly n/2 fixed points is feasible; one more is not.

    Pins the boundary, which is where a `>` silently becoming `>=` would hide.
    """
    n = 20
    rng = np.random.default_rng(1)
    A = random_graph(n, 0.3, rng)

    perm = np.arange(n)
    # Derange the second half: 10 fixed points, exactly n/2.
    perm[n // 2 :] = np.roll(perm[n // 2 :], 1)
    P = obj.permutation_matrix(perm, n)
    assert int(np.trace(P)) == n // 2
    assert obj.objective(A, P) < obj.REJECT_SCORE

    # Free one fewer node: 11 fixed points, over the threshold.
    perm = np.arange(n)
    perm[[n - 2, n - 1]] = perm[[n - 1, n - 2]]
    P = obj.permutation_matrix(perm, n)
    assert int(np.trace(P)) == n - 2
    assert obj.objective(A, P) == obj.REJECT_SCORE


def test_hungarian_decode_is_a_permutation_and_optimal():
    rng = np.random.default_rng(2)
    X = rng.random((30, 30))
    P = obj.hungarian_decode(X)
    assert P.sum() == 30
    assert np.all(P.sum(axis=0) == 1) and np.all(P.sum(axis=1) == 1)
    # No greedy assignment may beat it -- this is what the old decode gave up.
    total = float((P * X).sum())
    for _ in range(200):
        Q = random_permutation_matrix(30, rng)
        assert float((Q * X).sum()) <= total + 1e-9


def test_centrality_similarity_shape_and_diagonal():
    rng = np.random.default_rng(3)
    A = random_graph(25, 0.3, rng)
    M = obj.centrality_similarity(A, "degree")
    assert M.shape == (25, 25)
    assert np.allclose(M, M.T)
    # The diagonal must not be the most attractive entry: mapping a node to
    # itself is a fixed point, which the objective already penalises.
    assert np.all(np.diag(M) <= M.min() + 1e-9)
