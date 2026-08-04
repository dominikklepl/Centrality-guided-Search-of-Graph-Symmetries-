"""Eigenvector centrality that survives the disconnected graphs in the dataset.

Every guided arm computes eigenvector centrality the same way: power iteration
first, dense solver as the fallback. The fallback was *stricter* than the thing
it was catching -- ``eigenvector_centrality_numpy`` raises
``nx.AmbiguousSolution`` on any disconnected graph, so a graph that failed to
converge *and* was disconnected killed the worker instead of being caught. That
is the crash in ``logs/run_run_tabu_centrality.err`` and
``logs/run_run_annealing_centrality.err`` of 2026-08-04.

The disconnected graphs are not a data bug. Three generator-correct mechanisms
produce all 246 of them (see ``src/data/graph_sampling.py``):

* ER at ``n=20, d=0.15`` sits essentially *on* the connectivity threshold
  ``ln(20)/20 = 0.1498``, so isolated nodes are the expected behaviour -- 65 of
  100 test graphs have one.
* LRM builds its base on ``n/2`` nodes, so ``n=50, d=0.15`` is an ER(25, 0.15)
  against a threshold of ``ln(25)/25 = 0.129`` -- barely above it, hence the
  ``[48, 1, 1]`` component profiles in 37-47% of those graphs.
* LRM adds each lateral edge with probability 0.15 over ``n/2`` pairs, so with
  probability ``0.85^25 = 1.7%`` it adds none and the two halves stay separate.
  That is the ``[25, 25]`` split seen once per 100 graphs at ``n=50, d=0.40``.

So the fix belongs in the centrality code, not the generator.

Only the fallback changes. The primary power-iteration call is untouched and is
tried first exactly as before, so every graph that already converges returns a
bit-identical vector -- the searches running on umbriel and the published V1
numbers stay comparable. Behaviour differs only for graphs that previously
raised.
"""

import networkx as nx

__all__ = ["eigenvector_centrality_safe"]


def eigenvector_centrality_safe(G, max_iter=1000):
    """``nx.eigenvector_centrality`` with a fallback that handles disconnection.

    Returns the same ``{node: value}`` dict the networkx functions return.

    On the fallback path the dense solver is applied per connected component
    rather than to the whole graph. Eigenvector centrality is only defined
    relative to a component's dominant eigenvector anyway -- across components
    there is no shared eigenvalue to normalise against, which is precisely why
    networkx refuses the disconnected case rather than returning something
    arbitrary. Solving per component makes that choice explicit.

    Isolated nodes get 0.0: they participate in no edge, so "least central" is
    the honest value and it keeps them mutually similar in the guidance matrix,
    which is the structurally correct grouping.
    """
    try:
        return nx.eigenvector_centrality(G, max_iter=max_iter)
    except nx.PowerIterationFailedConvergence:
        pass

    centrality = {}
    for component in nx.connected_components(G):
        if len(component) == 1:
            centrality[next(iter(component))] = 0.0
            continue
        centrality.update(nx.eigenvector_centrality_numpy(G.subgraph(component)))
    return centrality
