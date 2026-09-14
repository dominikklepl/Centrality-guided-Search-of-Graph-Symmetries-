#!/bin/env python3
# pylint: disable=C0111 # missing function docstring
# pylint: disable=C0103 # UPPER case


import random
import numpy as np
import networkx as nx
from .annealer import Annealer
from .sprime import SPrimeAnnealMixin

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.utils.centrality import eigenvector_centrality_safe  # noqa: E402
from src.utils.objective import guidance_matrices  # noqa: E402
from src.utils.guidance_control import (  # noqa: E402
    GUIDANCE_CONTROL,
    KEEP_FIXED_POINT_MECHANISM,
    degrade,
)


def count_fp(perm):
    count = 0
    for i, v in enumerate(perm):
        if i == v:
            count += 1
    return count


def similarity_matrix(A, centrality_type="eigenvector", division_constant=1.0):
    """``M[i, j] = 1 / (division_constant + |c_i - c_j|)`` in annealing's own form.

    Kept separate from ``src.utils.objective.centrality_similarity`` because the
    diagonals differ and the diagonal is read: `move` indexes the matrix at
    ``(node, its image)``, and a node whose image is itself is a fixed point, so
    here ``M[i, i] = 1 / division_constant`` is the largest entry in the row --
    the published SGSA treats a fixed point as maximally similar and its results
    were measured under that. The house version sets the diagonal from a 1e4
    difference instead. Blending must inherit the convention of the arm it
    guides, which is what the ``builder`` hook in ``guidance_matrices`` is for.
    """
    G = nx.from_numpy_array(A)

    if centrality_type == "eigenvector":
        # 100 iterations might not be sufficient; the dense fallback is applied
        # per connected component (src/utils/centrality.py) because the plain
        # numpy solver refuses the 246 legitimately disconnected graphs.
        centrality = eigenvector_centrality_safe(G)
    elif centrality_type == "betweenness":
        centrality = nx.betweenness_centrality(G)
    elif centrality_type == "degree":
        centrality = nx.degree_centrality(G)
    elif centrality_type == "clustering":
        centrality = nx.clustering(G)
    else:
        raise ValueError(
            f"unknown centrality {centrality_type!r}; a blend name reaches here "
            "only if the restart layer failed to resolve it to a measure"
        )

    values = np.array([centrality[i] for i in range(len(centrality))], dtype=float)
    # `SYM_GUIDANCE_CONTROL` degrades the information without touching the code
    # path, the restart count or the random stream; `real` is a no-op.
    values = degrade(values, A, centrality_type)
    diff_matrix = np.abs(values.reshape(-1, 1) - values.reshape(1, -1))
    # The constant avoids division by zero; the higher it is, the more even the
    # choices become.
    return 1.0 / (division_constant + diff_matrix)


class SymmetryAproximator(SPrimeAnnealMixin, Annealer):
    def __init__(
        self,
        state,
        A,
        B,
        mfp=None,
        probability_constant=0.01,
        division_constant=1,
        centrality_type="eigenvector",
        similarity_matrix=None,
    ):
        """
        state - initial permutation,
        A - adjacency matrix of a graph,
        B - in this case just A,
        mfp - maximum fixed points; defaults to N-2, which excludes only the
              identity permutation and thereby keeps the S' denominator positive,
        probability_constant, division_constant - constants used when working with similarities
        centrality_type - type of centrality to use ("eigenvector", "betweenness", "degree", or "clustering")
        similarity_matrix - a precomputed matrix, which overrides centrality_type
              and division_constant. Under a searched guidance blend the restart
              layer decides which matrix each run gets, and centrality_type then
              names the blend rather than a measure.
        """
        self.N, self.lfp, self.fp = A.shape[0], 0, 0
        self.mfp = self.N - 2 if mfp is None else mfp
        self.A = self.B = A
        self.division_constant = division_constant
        self.probability_constant = probability_constant
        self.centrality_type = centrality_type
        if B is not None:
            self.B = B
        self.iNeighbor, self.dNeighbor = [], [set() for _ in range(self.N)]
        for i in range(self.N):
            neigh = set()
            for j in range(self.N):
                if A[j, i] == 1 and i != j:
                    neigh.add(j)
            self.iNeighbor.append(neigh)

        # compute the similarity matrix. If two vertices have similar degree, they will have a higher value in this matrix
        self.similarity_matrix = (
            np.asarray(similarity_matrix, dtype=float)
            if similarity_matrix is not None
            else self.compute_similarity_matrix(
                self.A, division_constant=self.division_constant
            )
        )

        for i, s in enumerate(state):
            neigh = []
            for j in range(self.N):
                if self.B[j, i] == 1:
                    neigh.append(j)
                    self.dNeighbor[s].add(state[j])

        super(SymmetryAproximator, self).__init__(state)

    # compute dE for vertex swap
    def diff(self, a, aN, b, bN):
        c = len(self.iNeighbor[a].symmetric_difference(aN))
        d = len(self.iNeighbor[b].symmetric_difference(bN))
        return c + d

    def compute_similarity_matrix(self, A, division_constant):
        """The instance's own matrix; see the module-level `similarity_matrix`."""
        return similarity_matrix(A, self.centrality_type, division_constant)

    # compute 1/4 ||A - pAp^T|| for given p, A
    def energy(self):
        n, m = self.A.shape[0], self.A.shape[1]
        B = self.B[:, self.state]
        diff = 0
        for r in range(n):
            v = self.state[r]
            for c in range(m):
                diff += abs(B[v, c] - self.A[r, c])

        return diff / 4

    def rewire(self, a, b, reset):
        if reset:
            self.fp = self.lfp
        ida, idb = self.state[a], self.state[b]
        # check whether a, b are neighbors
        neighbors = idb in self.dNeighbor[ida]
        # delete for everyone
        for i in range(self.N):
            if ida in self.dNeighbor[i]:
                self.dNeighbor[i].remove(ida)
            if idb in self.dNeighbor[i]:
                self.dNeighbor[i].remove(idb)

        # add to new neighborhoods
        for n in self.dNeighbor[ida]:
            self.dNeighbor[n].add(idb)
        for n in self.dNeighbor[idb]:
            self.dNeighbor[n].add(ida)

        # fix swapped vertices
        self.dNeighbor[ida], self.dNeighbor[idb] = (
            self.dNeighbor[idb],
            self.dNeighbor[ida],
        )

        if ida in self.dNeighbor[ida]:
            self.dNeighbor[ida].remove(ida)
        if idb in self.dNeighbor[idb]:
            self.dNeighbor[idb].remove(idb)
        if neighbors:
            self.dNeighbor[ida].add(idb)
            self.dNeighbor[idb].add(ida)

    def check_fp(self, a, b):
        temp = self.fp
        if a == b:
            return False
        if self.state[a] == a:
            temp -= 1
        if self.state[b] == b:
            temp -= 1
        if self.state[a] == b:
            temp += 1
        if self.state[b] == a:
            temp += 1
        # With mfp = N-2 this rejects the identity permutation and nothing else,
        # which is what keeps the S' denominator positive. See sprime.py.
        if temp > self.mfp:
            return False
        self.lfp = self.fp
        self.fp = temp
        return True

    def move(self):
        a = random.randint(
            0, len(self.state) - 1
        )  # random choice works significantly better then a choice based on how "bad" the vertex and its image are

        # choose the vertex to swap images with:

        # list of energy differences for each possible swap. Start with zeros
        energy_diffs = np.zeros(len(self.state))
        image_a = self.state[a]

        sim_a = self.similarity_matrix.item(a, image_a)  # similarity of a -> image of a

        for b in range(len(self.state)):
            image_b = self.state[b]

            # If the swap would create a fixed point, leave the energy
            # difference at 0, i.e. at the `probability_constant` floor once
            # normalised. This is SGSA's fixed-point repulsion;
            # `similarity_matrix` makes M[i, i] the largest entry in its row, so
            # the diagonal rewards a fixed point and cannot be the source.
            #
            # The mechanism is centrality-dependent, so `uniform_fp - uniform`
            # is identically zero here: with flat centralities every similarity
            # entry is the same constant and keeping or dropping this exclusion
            # computes the same energy difference. The separable repellent is
            # the tabu family's masked diagonal (M[u, sigma(u)] = 0 against
            # 1/beta), which survives flattening; SA has no analogue.
            fp_move = a == image_b or b == image_a
            if not (a == b or (fp_move and KEEP_FIXED_POINT_MECHANISM)):
                sim_b = self.similarity_matrix.item(
                    b, image_b
                )  # similarity of b -> image of b

                sim_a_new = self.similarity_matrix.item(
                    a, image_b
                )  # similarity of a -> image of b
                sim_b_new = self.similarity_matrix.item(
                    b, image_a
                )  # similarity of b -> image of a

                # Calculate energy difference. We want this value to be as large as possible
                energy_diff = sim_a_new + sim_b_new - sim_a - sim_b
                energy_diffs[b] = energy_diff

        # choose the second vertex b that will swap images with a using the energy differences as a probability distribution.
        # probability constant is used to avoid division by zero. Also, the higher it is, the more even the choices will be
        energy_diffs = [
            max(self.probability_constant, energy_diff) for energy_diff in energy_diffs
        ]
        # Normalize to create a probability distribution
        energy_diffs_probs = np.array(energy_diffs) / sum(energy_diffs)

        # Choose b based on energy differences as probability distribution
        b = np.random.choice(range(len(self.state)), p=energy_diffs_probs)

        if self.check_fp(a, b):
            ida, idb = self.state[a], self.state[b]
            aN, bN = self.dNeighbor[ida], self.dNeighbor[idb]

            # compute initial energy
            initial = self.diff(ida, aN, idb, bN)
            self.rewire(a, b, False)
            # update permutation
            self.state[a], self.state[b] = self.state[b], self.state[a]
            aN, bN = self.dNeighbor[ida], self.dNeighbor[idb]

            # compute new energy
            after = self.diff(ida, aN, idb, bN)
            return (after - initial) / 2, a, b
        return 0, a, b


def check(perm):
    """Check if a permutation has a fixed point"""
    for i, v in enumerate(perm):
        if i == v:
            return True
    return False


def annealing(
    a,
    b=None,
    temp=1,
    steps=30000,
    runs=4,
    fp=None,
    division_constant=1,
    probability_constant=0.01,
    centrality_type="all",
    weights=None,
    patience=None,
    stats=None,
):
    """`patience` and `stats` carry the same meaning as in `src/annealing/sa.py`.

    `centrality_type` is the guidance blend: "all" cycles the four centrality
    measures across the `runs` restarts, "mixture" gives every restart the same
    matrix blended from all four under `weights`, and a single measure name
    repeats that measure. `runs` is the total number of anneals in every case --
    it used to be the number *per measure*, so "all" quietly cost four times the
    budget of the unguided arm and the blend mode could have been preferred for
    its compute rather than its guidance.
    """
    N = len(a)

    # One matrix per restart, built with annealing's own convention rather than
    # the house one; see `similarity_matrix` above for why the two differ.
    matrices = guidance_matrices(
        np.asarray(a, dtype=float),
        centrality_type,
        runs,
        weights,
        division_constant,
        builder=similarity_matrix,
    )

    best_state, best_energy = None, None
    total_used = 0

    for M in matrices:
        perm = np.random.permutation(N)
        while check(perm):
            perm = np.random.permutation(N)

        SA = SymmetryAproximator(
            list(perm),
            a,
            b,
            fp,
            division_constant=division_constant,
            probability_constant=probability_constant,
            similarity_matrix=M,
        )
        SA.Tmax = temp
        # Tmin only guards the cooling schedule; scale it with Tmax so the
        # guard stays meaningful now that dS' (and hence the useful
        # temperature) is of order 1e-3 rather than the integer-valued dD
        # the old code annealed on.
        SA.Tmin = 0.01 * temp
        SA.steps = steps
        SA.patience = patience
        SA.copy_strategy = "slice"
        state, _ = SA.anneal()
        total_used += SA.steps_used

        fps_in_best_state = count_fp(state)

        e = (
            4
            * SA.energy()
            / ((N * (N - 1)) - (fps_in_best_state * (fps_in_best_state - 1)))
        )
        if best_energy is None or e < best_energy:
            best_state, best_energy = state, e

    if stats is not None:
        stats["steps_used"] = total_used
        stats["steps_offered"] = runs * steps

    return best_state, best_energy
