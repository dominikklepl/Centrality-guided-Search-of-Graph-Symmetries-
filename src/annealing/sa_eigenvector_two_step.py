#!/bin/env python3
# pylint: disable=C0111 # missing function docstring
# pylint: disable=C0103 # UPPER case


import random
import numpy as np
import networkx as nx
from .annealer import Annealer
from .sprime import SPrimeAnnealMixin


def count_fp(perm):
    count = 0
    for i, v in enumerate(perm):
        if i == v:
            count += 1
    return count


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
    ):
        """
        state - initial permutation,
        A - adjacency matrix of a graph,
        B - in this case just A,
        mfp - maximum fixed points; defaults to N-2, which excludes only the
              identity permutation and thereby keeps the S' denominator positive,
        probability_constant, division_constant - constants used when working with similarities
        centrality_type - type of centrality to use ("eigenvector", "betweenness", "degree", or "clustering")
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
        self.similarity_matrix = self.compute_similarity_matrix(
            self.A, division_constant=self.division_constant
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
        """
        Input: A - adjacency matrix of a graph.
        Output: a similarity matrix based on the selected centrality measure of the graph.
        """

        G = nx.from_numpy_array(A)

        # Calculate centrality based on selected method
        if self.centrality_type == "eigenvector":
            try:
                centrality = nx.eigenvector_centrality(
                    G, max_iter=1000
                )  # 100 iterations might not be sufficient
            except nx.PowerIterationFailedConvergence:
                # Fallback to numpy implementation if the standard one fails
                centrality = nx.eigenvector_centrality_numpy(G)
        elif self.centrality_type == "betweenness":
            centrality = nx.betweenness_centrality(G)
        elif self.centrality_type == "degree":
            centrality = nx.degree_centrality(G)
        elif self.centrality_type == "clustering":
            centrality = nx.clustering(G)
        else:
            # Default to eigenvector centrality if invalid type is specified
            print(
                f"Warning: Invalid centrality type '{self.centrality_type}'. Using eigenvector centrality."
            )
            try:
                centrality = nx.eigenvector_centrality(G, max_iter=1000)
            except nx.PowerIterationFailedConvergence:
                centrality = nx.eigenvector_centrality_numpy(G)

        n = len(centrality)
        diff_matrix = np.zeros((n, n))

        # Fill the difference matrix with absolute differences of centralities
        for i in range(n):
            for j in range(n):
                diff_matrix[i, j] = abs(centrality[i] - centrality[j])

        # compute the inverse of the distance matrix - create a form of similariy measure.
        # Add a constant to avoid division by zero. The higher the constant, the more even the choices will be
        similarity_matrix = 1.0 / (division_constant + diff_matrix)

        return similarity_matrix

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

            # if the swap would create a fixed point, let the energy difference stay at 0 (it will be normalized later)
            if not (a == image_b or b == image_a or a == b):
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
    runs=1,
    fp=None,
    division_constant=1,
    probability_constant=0.01,
    centrality_type="eigenvector",
    patience=None,
    stats=None,
):
    """`patience` and `stats` carry the same meaning as in `src/annealing/sa.py`;
    note that `steps_offered` counts every centrality type, since the best-of-four
    convention makes one call `len(centrality_types) * runs` annealing runs."""
    N = len(a)

    # Determine which centrality types to use
    centrality_types = (
        ["eigenvector", "betweenness", "degree", "clustering"]
        if centrality_type == "all"
        else [centrality_type]
    )

    # Store best results for each centrality type
    centrality_results = []
    total_used = 0

    for cent_type in centrality_types:
        best_state_for_centrality, best_energy_for_centrality = None, None

        for _ in range(runs):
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
                centrality_type=cent_type,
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
            if best_energy_for_centrality is None or e < best_energy_for_centrality:
                best_state_for_centrality, best_energy_for_centrality = state, e

        centrality_results.append(
            (best_state_for_centrality, best_energy_for_centrality)
        )

    # Select the overall best solution across all centralities
    best_state, best_energy = min(centrality_results, key=lambda x: x[1])

    if stats is not None:
        stats["steps_used"] = total_used
        stats["steps_offered"] = len(centrality_types) * runs * steps

    return best_state, best_energy
