"""The disconnected-graph crash of 2026-08-04, and the guarantee that the fix
changed nothing else.

``eigenvector_centrality_numpy`` raises ``nx.AmbiguousSolution`` on any
disconnected graph, so it was a strictly *narrower* fallback than the
``nx.eigenvector_centrality`` it was catching. A graph that both failed to
converge and was disconnected killed the worker -- twice in each of the
SGTS and SGSA production runs.

Two things have to hold. The fix must handle disconnection, and it must leave
every already-computed result alone: the primary power-iteration call is still
tried first and still returns first, so no converging graph moves.
"""

import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.utils.centrality import eigenvector_centrality_safe  # noqa: E402


def test_matches_power_iteration_when_it_converges():
    """The whole point of the fix being surgical: converging graphs are untouched."""
    for seed in range(20):
        G = nx.erdos_renyi_graph(40, 0.2, seed=seed)
        if not nx.is_connected(G):
            continue
        expected = nx.eigenvector_centrality(G, max_iter=1000)
        got = eigenvector_centrality_safe(G)
        assert got.keys() == expected.keys()
        for node in expected:
            assert got[node] == expected[node], f"seed {seed}, node {node} moved"


def test_isolated_node_does_not_raise():
    """The ER n=20 d=0.15 case -- 65 of 100 test graphs look like this."""
    G = nx.erdos_renyi_graph(19, 0.3, seed=0)
    G.add_node(19)
    assert not nx.is_connected(G)

    # Power iteration itself tolerates this one -- it converges and hands the
    # isolated node a numerical zero -- so the assertion is that the wrapper
    # stays out of the way, not that the fallback fires.
    c = eigenvector_centrality_safe(G)
    assert set(c) == set(G.nodes)
    assert np.all(np.isfinite(list(c.values())))
    assert c[19] == pytest.approx(0.0, abs=1e-12)


def test_two_equal_components_do_not_raise():
    """The LRM case with no lateral edge -- 0.85^25 = 1.7% of graphs at n=50."""
    half = nx.erdos_renyi_graph(25, 0.4, seed=1)
    G = nx.disjoint_union(half, half)
    assert not nx.is_connected(G)
    assert sorted(len(c) for c in nx.connected_components(G)) == [25, 25]

    c = eigenvector_centrality_safe(G)
    assert set(c) == set(G.nodes)
    assert np.all(np.isfinite(list(c.values())))
    # Identical halves, so the two components must score identically -- solving
    # per component is what makes this true.
    for i in range(25):
        assert c[i] == pytest.approx(c[i + 25])


# The two graphs that actually crashed the SGTS and SGSA production runs of
# 2026-08-04, found by sweeping all 4358 graphs for the pair of conditions.
# Both are the LRM zero-lateral-edge case: two 25-node halves, no bridge. The
# halves are near-identical after rewiring, so the leading eigenvalue is
# near-degenerate and power iteration oscillates -- and the graph is
# disconnected, so the fallback then refused it too. Building one by hand does
# not reproduce it (exactly identical halves converge fine), so the regression
# needs the real thing.
#
# Generator v4 conditions the splits on connectivity, so these two are no longer
# *in* data/test -- they were redrawn. They are still perfectly reproducible as
# the attempt-0 draw of their cell, which is what the filter now rejects, so the
# test reconstructs them from the seed rather than loading a file. That also
# keeps the two fixes independent: the centrality fallback must stay correct on
# a disconnected graph even though the generator no longer emits one, because
# `guidance_matrices` is reachable from ad-hoc analyses and the `data/test_large`
# splits too.
# The v5 cells that crashed the workers no longer exist -- `rew` is a percentage
# of the edges since generator v7, so the same label draws a different graph.
# These are attempt-0 draws of current cells that the connectivity filter rejects.
CRASHERS = [
    ("LRM_ER_rewired", 50, 0.15, 0, 0),
    ("LRM_ER_rewired", 50, 0.15, 0, 4),
]


def _prefilter_draw(family, n, density, rewiring, index):
    """The graph the generator drew before the connectivity filter existed."""
    sys.path.append(str(Path(__file__).resolve().parents[1] / "scripts"))
    from generate_graphs import derive_seed, sample_one

    seed = derive_seed("test", family, n, int(round(density * 100)),
                       rewiring, index, attempt=0)
    return sample_one(family, n, density, rewiring, seed)


@pytest.mark.parametrize("family,n,density,rewiring,index", CRASHERS)
def test_real_crashing_graph_is_handled(family, n, density, rewiring, index):
    """A disconnected draw: the numpy solver raises, the fallback must not."""
    G = _prefilter_draw(family, n, density, rewiring, index)

    assert not nx.is_connected(G)
    with pytest.raises(nx.AmbiguousSolution):
        nx.eigenvector_centrality_numpy(G)

    c = eigenvector_centrality_safe(G)
    assert set(c) == set(G.nodes)
    assert np.all(np.isfinite(list(c.values())))


@pytest.mark.parametrize("builder_name", ["sgts", "sgsa", "shared"])
def test_guided_arms_build_a_matrix_for_a_disconnected_graph(builder_name):
    """Every call site, on a graph that used to kill the worker."""
    A = nx.to_numpy_array(_prefilter_draw(*CRASHERS[0]))
    n = A.shape[0]

    if builder_name == "sgts":
        from src.tabu.tabu_centrality import similarity_matrix

        M = similarity_matrix(A, "eigenvector", beta=0.1)
    elif builder_name == "sgsa":
        from src.annealing.sa_eigenvector_two_step import similarity_matrix

        M = similarity_matrix(A, "eigenvector", division_constant=1.0)
    else:
        from src.utils.objective import centrality_similarity

        M = centrality_similarity(A, "eigenvector", division_constant=1.0)

    assert M.shape == (n, n)
    assert np.all(np.isfinite(M))
