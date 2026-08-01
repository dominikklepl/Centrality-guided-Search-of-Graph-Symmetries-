"""Tests for the memetic arm and the wide rounding pool.

The two claims that make BASIN-TS reportable are both monotonicity claims, and
both are checked here rather than assumed:

* taboo search warm-started from a permutation never returns a worse one;
* the wide rounding pool never scores worse than the standard one for the same
  soft matrix.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.basin.memetic import refine, score_perm  # noqa: E402
from src.basin.opt import BASIN, _sinkhorn  # noqa: E402
from src.tabu.tabu import robust_tabu  # noqa: E402


def random_graph(n, p, seed):
    rng = np.random.default_rng(seed)
    A = (rng.random((n, n)) < p).astype(np.int64)
    A = np.triu(A, 1)
    return A + A.T


@pytest.mark.parametrize("n,seed", [(20, 0), (20, 1), (50, 2)])
def test_warm_start_is_monotone(n, seed):
    """Refinement never returns a permutation worse than the one it was given."""
    A = random_graph(n, 0.3, seed)
    rng = np.random.default_rng(seed + 100)
    start = list(rng.permutation(n))
    # Guard the premise rather than the conclusion: a start with too many fixed
    # points would be silently replaced by a random derangement.
    if sum(i == v for i, v in enumerate(start)) > n - 2:
        pytest.skip("degenerate start")

    out = refine(A, start, iterations=500, tenure_lo=0.5, tenure_hi=0.6, seed=seed)

    assert sorted(int(v) for v in out) == list(range(n))
    assert score_perm(A, out)[1] <= score_perm(A, start)[1] + 1e-12


def test_refinement_improves_a_mediocre_start():
    """Refinement is not a no-op: it strictly improves an unpolished start.

    Deliberately *not* a test that warm-starting beats an equal-budget cold
    start. It does not, from a start this weak -- measured here, 200 iterations
    of taboo search from a random derangement beat 200 iterations from the best
    of 40 random permutations on 5 of 6 graphs. That is a statement about how
    strong the local search is, not about the composition: whether BASIN's
    output is a good enough start to be worth keeping is an empirical question
    about BASIN, and it is what the tuning run answers.
    """
    improved = 0
    for seed in range(6):
        A = random_graph(30, 0.3, seed)
        rng = np.random.default_rng(seed + 500)
        cands = [list(rng.permutation(30)) for _ in range(40)]
        good = min(cands, key=lambda p: score_perm(A, p)[1])
        after = score_perm(A, refine(A, good, 200, 0.5, 0.6, seed=seed))[1]
        improved += after < score_perm(A, good)[1]
    assert improved == 6


def test_infeasible_init_falls_back():
    """An init that is not a feasible permutation is ignored, not fatal."""
    A = random_graph(20, 0.3, 7)
    out, _ = robust_tabu(A, iterations=100, runs=1, seed=0, init=list(range(20)))
    assert sorted(out) == list(range(20))
    # The identity has F = n > mfp, so it must have been replaced.
    assert out != list(range(20))


def test_sinkhorn_is_doubly_stochastic():
    rng = np.random.default_rng(0)
    Q = _sinkhorn(rng.random((25, 25)), iters=200)
    assert np.allclose(Q.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(Q.sum(axis=0), 1.0, atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_wide_rounding_never_worse(seed):
    """Same descent, two pools: wide is a superset, so it cannot lose."""
    A = random_graph(30, 0.3, seed)
    scores = {}
    for mode in ("standard", "wide"):
        opt = BASIN(A=A, m=60, beta=10.0, learning_rate=1e-3, max_iter=200,
                    rounding=mode, seed=seed)
        P, _, _ = opt.fit()
        perm = np.argmax(P, axis=1)
        scores[mode] = score_perm(A, perm)[1]
    assert scores["wide"] <= scores["standard"] + 1e-9


def test_rounding_argument_is_validated():
    A = random_graph(10, 0.3, 0)
    with pytest.raises(ValueError):
        BASIN(A=A, m=10, rounding="best")
