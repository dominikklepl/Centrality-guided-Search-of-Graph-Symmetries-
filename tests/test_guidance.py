"""One guidance space, five guided arms: containment and equal cost.

The blend mode -- best-of-four across the restarts, or one matrix blended from
all four with free weights -- is a searched conditional parameter shared by
SGSA, SGQSA, SGTS, SGPSO and SGDE. Two properties make that space honest, and
they are what this module checks for each arm in turn:

**Containment.** The single-centrality categorical the space replaced is not
lost, because a mixture pinned to a simplex vertex *is* that measure's guidance.
If any arm broke that -- by normalising one path and not the other, or by
blending a different family's matrix -- the new space would be a narrowing
dressed as a generalisation.

**Equal cost.** Both modes spend exactly ``n_runs`` restarts. A mode that bought
extra restarts would be selected for its compute rather than its guidance, which
is the failure `scripts/hyperopt_population.py` documents for the iteration
budget.
"""

import random
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.annealing.sa_eigenvector_two_step import annealing  # noqa: E402
from src.de import de_centrality as dec  # noqa: E402
from src.pso import pso_centrality as psoc  # noqa: E402
from src.qsa.qsa_centrality import restart_matrices  # noqa: E402
from src.tabu.tabu_centrality import guided_tabu  # noqa: E402
from src.utils.objective import CENTRALITY_TYPES  # noqa: E402

VERTEX = {"degree": 1.0}


def graph(n=24, p=0.3, seed=11):
    G = nx.erdos_renyi_graph(n, p, seed=seed)
    return nx.to_numpy_array(G)


# --- containment: a simplex vertex reproduces that measure's own guidance ------


def _seeded_annealing(A, **kwargs):
    """`annealing` draws from the global streams, so pin both around the call."""
    random.seed(0)
    np.random.seed(0)
    return annealing(A, **kwargs)


def test_sa_vertex_mixture_matches_the_single_measure():
    A = graph()
    single = _seeded_annealing(A, steps=300, runs=2, centrality_type="degree")
    mixed = _seeded_annealing(
        A, steps=300, runs=2, centrality_type="mixture", weights=VERTEX
    )
    assert list(single[0]) == list(mixed[0])
    assert single[1] == pytest.approx(mixed[1])


def test_tabu_vertex_mixture_matches_the_single_measure():
    A = graph()
    common = dict(iterations=150, runs=2, seed=4, candidate_fraction=0.5)
    single = guided_tabu(A, centrality_type="degree", **common)
    mixed = guided_tabu(A, centrality_type="mixture", weights=VERTEX, **common)
    assert list(single[0]) == list(mixed[0])
    assert single[1] == pytest.approx(mixed[1])


def test_qsa_vertex_mixture_matches_the_single_measure():
    A = graph()
    single = restart_matrices(A, {"centrality_type": "degree"}, 3)
    mixed = restart_matrices(
        A, {"centrality_type": "mixture", "weights": VERTEX}, 3
    )
    for M, N in zip(single, mixed):
        assert np.allclose(M, N)


@pytest.mark.parametrize("mod", [psoc, dec])
def test_population_vertex_mixture_matches_the_single_measure(mod):
    A = graph(n=16)
    common = dict(n_runs=2, seed=7, max_iter=40, patience=20)
    single = mod.optimize_multiple_runs(A, centrality_type="degree", **common)
    mixed = mod.optimize_multiple_runs(
        A, centrality_type="mixture", weights=VERTEX, **common
    )
    assert np.array_equal(single[0], mixed[0])
    assert single[1] == pytest.approx(mixed[1])


# --- equal cost: both modes issue the same number of restarts ------------------


@pytest.mark.parametrize("blend", ["all", "mixture"])
def test_sa_spends_the_same_anneals_either_way(blend):
    A = graph()
    stats = {}
    annealing(
        A, steps=200, runs=4, centrality_type=blend,
        weights={c: 1.0 for c in CENTRALITY_TYPES}, stats=stats,
    )
    assert stats["steps_offered"] == 4 * 200


@pytest.mark.parametrize("blend", ["all", "mixture"])
def test_tabu_spends_the_same_iterations_either_way(blend):
    A = graph()
    stats = {}
    guided_tabu(
        A, iterations=100, runs=4, seed=2, candidate_fraction=0.5,
        centrality_type=blend, weights={c: 1.0 for c in CENTRALITY_TYPES},
        stats=stats,
    )
    assert stats["iterations_offered"] == 4 * 100


@pytest.mark.parametrize("mod,cls", [(psoc, "CentralityParticleSwarmOptimizer"),
                                     (dec, "CentralityDifferentialEvolution")])
@pytest.mark.parametrize("blend", ["all", "mixture"])
def test_population_builds_one_optimiser_per_restart(mod, cls, blend, monkeypatch):
    A = graph(n=14)
    built = []
    original = getattr(mod, cls)

    def counting(*args, **kwargs):
        built.append(kwargs.get("similarity_matrix"))
        return original(*args, **kwargs)

    monkeypatch.setattr(mod, cls, counting)
    mod.optimize_multiple_runs(
        A, n_runs=4, seed=3, max_iter=30, patience=15, centrality_type=blend,
        weights={c: 1.0 for c in CENTRALITY_TYPES},
    )
    assert len(built) == 4
    # And the guidance really does vary under "all" and really is constant under
    # "mixture" -- the count alone would pass either way.
    distinct = len({id(M) for M in built})
    assert distinct == (4 if blend == "all" else 1)
