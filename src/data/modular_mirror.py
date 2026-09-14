"""A planted-symmetry family where centrality guidance has something to do.

The rewired LRM is saturated: on the V2 test set the plain taboo search reaches
S' = 0 on every unrewired graph and matches or beats the constructive bound on
1599 of 1600, so the family cannot separate methods. The reason is not the size
of the graphs but the shape of the construction -- an LRM's two halves are
independent ER draws, so a mirrored pair is the *unique* centrality-nearest
node and any method with a structural signal walks straight to it.

The fix has to make the search hard while keeping the planted optimum known,
and -- the point of this family -- while leaving the centralities genuinely
informative rather than either useless or decisive. That is a balance, and it
is worth being explicit about why:

* Any automorphism preserves every centrality exactly, so at zero perturbation
  a mirrored pair always has *identical* centrality. The guidance signal is
  never absent. What varies is how many other nodes share that value.
* If a centrality pins the partner uniquely (the LRM case), greedy centrality
  matching solves the instance and the search is irrelevant.
* If a centrality is flat (a regular graph -- its Perron vector is constant, so
  eigenvector centrality carries nothing), guidance cannot help at all.

The useful regime is in between: the centralities should identify a *class* of
plausible partners, and the search should have to resolve which member of the
class is the right one. This module builds that regime by making the base graph
modular with near-exchangeable nodes inside each module. Eigenvector and
betweenness then separate the modules -- different modules get different
internal densities and different bridge loads -- while nodes within a module are
structurally alike. Guidance narrows the candidate set from n to about n/c; the
within-module matching is what the search still has to do.

The construction, in order:

1. A base ``B`` on ``n/2`` nodes: ``c`` modules, module ``j`` with its own
   internal density, joined by a sparse bridge layer.
2. Mirror it: ``G = B (+) B`` with lateral edges ``(i, i + n/2)``. The half-swap
   ``sigma(i) = i + n/2`` is an exact automorphism, so ``S' = 0`` -- provably
   optimal, since S' >= 0.
3. Perturb with ``k`` degree-preserving double-edge swaps, so the
   perturbation leaves no degree fingerprint pointing at the broken pairs. As
   with the LRM, the half-swap's score after perturbation is an upper bound on
   the optimum, not the optimum itself.

Real-world reading, which is why this family is worth adding rather than just
raising the LRM's rewiring count: the half-swap *is* an interhemispheric mirror,
and brain networks are modular with a small set of high-betweenness bridge
regions and approximate bilateral symmetry. Homotopic left/right regions are the
planted orbit; the asymmetry is what an approximate automorphism measures.
"""

import numpy as np


def _modular_base(m, num_modules, densities, bridge_density, rng):
    """A modular graph on `m` nodes as a dense 0/1 adjacency matrix.

    `densities` is one internal density per module -- they are deliberately
    unequal, because that is what gives eigenvector centrality something to
    separate the modules by. `bridge_density` is the probability of an edge
    between two nodes in different modules; it is small, so the between-module
    paths funnel through few edges and betweenness spikes on their endpoints.
    """
    sizes = [m // num_modules] * num_modules
    for i in range(m - sum(sizes)):  # spread any remainder
        sizes[i] += 1
    label = np.concatenate([np.full(s, j) for j, s in enumerate(sizes)])

    same = label[:, None] == label[None, :]
    p = np.where(same, np.asarray(densities)[label][:, None], bridge_density)

    upper = np.triu(rng.random((m, m)) < p, 1)
    A = (upper | upper.T).astype(float)
    np.fill_diagonal(A, 0.0)
    return A, label


def _flatten_degrees(A, label, rng, sweeps=60):
    """Reduce the degree variance without touching the module structure.

    Note what will *not* work here: a double-edge swap preserves every degree by
    construction (each of the four endpoints loses one edge and gains one), so no
    sequence of them can change the degree variance at all. Flattening the degree
    sequence necessarily means changing it.

    The move used instead relocates a single endpoint *within its own module*:
    edge ``(i, j)`` becomes ``(i, l)`` where ``l`` is another node of ``j``'s
    module. The edge stays in the same block category, so every block's edge
    count -- and with it the modularity and the density contrast the centralities
    read -- is preserved exactly, while ``j`` loses a degree and ``l`` gains one.
    Accepting only variance-reducing moves walks the degree sequence toward flat.

    Flat degrees matter because degree is the cheap signal: while mirrored nodes
    are separable by degree alone, no search has to work and no guidance beyond
    degree can show a benefit.
    """
    A = A.copy()
    n = A.shape[0]
    members = {j: np.flatnonzero(label == j) for j in np.unique(label)}

    for _ in range(sweeps):
        iu = np.triu_indices(n, 1)
        edges = [(i, j) for i, j in zip(*iu) if A[i, j]]
        rng.shuffle(edges)
        for i, j in edges:
            if not A[i, j]:
                continue
            deg = A.sum(axis=1)
            # Move the endpoint whose degree is furthest above the mean; the
            # candidate must sit in the same module as the endpoint it replaces
            # so the edge does not change category.
            for src, other in ((j, i), (i, j)):
                pool = members[label[src]]
                cand = pool[(pool != src) & (pool != other) & (A[other, pool] == 0)]
                if not len(cand):
                    continue
                # Prefer the lowest-degree candidate: that is the move that most
                # reduces the spread.
                dst = cand[np.argmin(deg[cand])]
                if deg[src] - deg[dst] <= 1:
                    continue  # already level; moving would only trade places
                A[other, src] = A[src, other] = 0
                A[other, dst] = A[dst, other] = 1
                break
    return A


def _degree_preserving_perturb(A, k, rng, max_tries=10000):
    """Apply `k` double-edge swaps, chosen anywhere in the graph.

    This is the perturbation axis. Unlike the LRM's rewiring -- which deletes an
    edge and adds one elsewhere, changing two degrees and leaving a trace -- a
    double-edge swap preserves every degree, so the broken orbit cannot be found
    by comparing degree sequences.
    """
    A = A.copy()
    n = A.shape[0]
    done = tries = 0
    while done < k and tries < max_tries:
        tries += 1
        i, j, p, q = rng.integers(0, n, 4)
        if len({i, j, p, q}) < 4:
            continue
        if not (A[i, j] and A[p, q]):
            continue
        if A[i, q] or A[p, j]:
            continue
        A[i, j] = A[j, i] = 0
        A[p, q] = A[q, p] = 0
        A[i, q] = A[q, i] = 1
        A[p, j] = A[j, p] = 1
        done += 1
    if done < k:
        raise RuntimeError(f"only {done} of {k} swaps were feasible")
    return A


def sample_modular_mirror(num_nodes, num_modules=4, mean_density=0.15,
                          density_spread=0.6, bridge_density=None,
                          lateral_density=0.85, perturbations=0,
                          flatten=True, seed=None):
    """One graph of the family. Returns `(A, half_swap)`.

    `density_spread` is how unequal the module densities are, as a fraction of
    `mean_density`: 0 makes every module the same (and the centralities stop
    separating them), 0.6 spans roughly 0.4x to 1.6x the mean.

    `lateral_density` is the probability of the homotopic edge `(i, i + n/2)`,
    matching the LRM's `SYMMETRY_DENSITY` convention. Those edges map onto
    themselves under the half-swap, so any number of them is compatible with the
    planted symmetry.

    `perturbations` is the count of degree-preserving double-edge swaps applied
    after mirroring -- the analogue of the LRM's `rew`, and 0 gives the exactly
    symmetric graph.
    """
    if num_nodes % 2:
        raise ValueError("num_nodes must be even; the mirror needs two halves")
    rng = np.random.default_rng(seed)
    m = num_nodes // 2
    # `mean_density` follows the LRM convention: it is the edge density of the
    # base graph on n/2 nodes, so this family and `LRM_ER_rewired` are comparable
    # at the same nominal density. Concentrating the edges into modules would
    # otherwise make the graph several times sparser than an ER base at the same
    # number -- at n=100, d=0.15 the naive construction gives a mean degree of
    # 2.3 against the LRM's 7.4 -- so the shape is chosen first and then scaled
    # to hit the target density exactly in expectation.
    shape = np.linspace(1 - density_spread, 1 + density_spread, num_modules)
    bridge_fraction = 0.1 if bridge_density is None else bridge_density / mean_density

    sizes = np.array([m // num_modules] * num_modules)
    sizes[: m - sizes.sum()] += 1
    within_pairs = (sizes * (sizes - 1) / 2).sum()
    between_pairs = m * (m - 1) / 2 - within_pairs
    # expected edges = sum_j C(size_j,2) * scale*shape_j + between * scale*frac*1
    unit = (sizes * (sizes - 1) / 2 * shape).sum() + between_pairs * bridge_fraction
    scale = mean_density * (m * (m - 1) / 2) / unit

    densities = np.clip(scale * shape, 0.0, 1.0)
    bridge_density = min(1.0, scale * bridge_fraction)

    B, label = _modular_base(m, num_modules, densities, bridge_density, rng)
    if flatten:
        B = _flatten_degrees(B, label, rng)

    A = np.zeros((num_nodes, num_nodes))
    A[:m, :m] = B
    A[m:, m:] = B
    lateral = rng.random(m) < lateral_density
    for i in np.flatnonzero(lateral):
        A[i, m + i] = A[m + i, i] = 1.0

    if perturbations:
        A = _degree_preserving_perturb(A, perturbations, rng)

    sigma = np.roll(np.arange(num_nodes), m)
    return A, sigma
