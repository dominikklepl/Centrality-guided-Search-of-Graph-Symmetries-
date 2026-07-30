import os
import pickle
import networkx as nx
import numpy as np

LARGE_NUMBER = 1000000

# Read once at import: max_fixed_points is called once per fitness evaluation,
# i.e. millions of times per run, so this cannot touch the environment per call.
_MFP_OVERRIDE = os.environ.get("SYM_GA_MFP", "")
_MFP_OVERRIDE = int(_MFP_OVERRIDE) if _MFP_OVERRIDE.lstrip("-").isdigit() else None


def max_fixed_points(n):
    """Largest number of fixed points a candidate may have.

    The default ``n - 2`` bars the identity permutation and nothing else: no
    permutation has exactly ``n - 1`` fixed points, so the next feasible value
    below ``n`` is ``n - 2``. Excluding the identity keeps ``adjusted_diff``
    finite and guarantees ``bitmap.sum() > 0`` in the guided fitness.

    GA and SGGA share this bound. In the submitted code they did not: GA capped
    fixed points at ``n/2`` while SGGA's guided mutation could not create them
    at all, so the two searched different sets of permutations and "GA vs SGGA"
    measured guidance plus a feasible-set restriction. See
    .neuroflow/tasks/inbox/text-13-ga-sgga-feasible-set.md.

    ``SYM_GA_MFP`` overrides the bound for both variants -- set it to 0 to
    restrict the search to derangements. Overriding via the environment rather
    than a lambda is deliberate: the islands model starts its workers with the
    forkserver method, which has to pickle whatever it is handed.
    """
    return n - 2 if _MFP_OVERRIDE is None else _MFP_OVERRIDE


def adjusted_diff(mdiff, fix_points, n):
    """``mdiff`` rescaled onto the pair count the score is actually taken over.

    The reported score is S' = mdiff / (n(n-1) - F(F-1)), but the submitted
    fitness optimised plain ``mdiff``, whose denominator is the full n(n-1).
    A candidate could therefore lower the optimised quantity by fixing nodes --
    every fixed node removes mismatched pairs for free -- while the quantity it
    was scored on barely moved. Multiplying by n(n-1) keeps the result in the
    same units as ``mdiff``, so the guidance weight in the SGGA fitness needs no
    retuning, while removing the payoff for fixed points.
    """
    return mdiff * (n * (n - 1)) / (n * (n - 1) - fix_points * (fix_points - 1))

def calculate_centralities(A):
    #https://stackoverflow.com/questions/75290487/bonacich-centrality-in-python
    centrality = np.dot(A,A)
    row_sum = np.sum(centrality, axis=1)
    total_of_row = sum(row_sum)
    row_sum_normalized = row_sum * 1/total_of_row
    return row_sum_normalized

def calculate_centralities2(A):
    g = nx.from_numpy_array(A)
    return np.array([x for x in nx.betweenness_centrality(g).values()])

def calculate_degree_centrality(A):
    g = nx.from_numpy_array(A)
    return np.array([x for x in nx.degree_centrality(g).values()])

class Fitness:
    def __init__(self, filename, sim):
        
        with open(filename, "rb") as f:
            source = pickle.load(f)

        self.matrix = source[sim]        
        #        self.matrix = np.loadtxt(filename, delimiter=",").astype(int)

        self.vertices = calculate_degree_centrality(self.matrix)        
        self.centralities = calculate_centralities(self.matrix)
        self.centralities2 = calculate_centralities2(self.matrix) # betweeness centrality
        
        
    def evaluate(self, individual):
        """ Returns fitness value.
        This is in fact tuple of three values:
        1. minus fitness including vertices info (centralities)
        2. number of fixed points
        3. minus fitness (difference of two matrices only)
        """
        permutation = individual

        n, _ = self.matrix.shape

        fix_points =  (permutation == range(n)).sum()
        if fix_points > max_fixed_points(n):
            return -LARGE_NUMBER, LARGE_NUMBER, -LARGE_NUMBER


        bitmap = permutation != range(n)
        same_vertices = n*(
            np.abs(self.centralities[permutation[bitmap]] - self.centralities[bitmap]).sum() +
            np.abs(self.centralities2[permutation[bitmap]] - self.centralities2[bitmap]).sum() +
            np.abs(self.vertices[permutation[bitmap]] - self.vertices[bitmap]).sum()
        )/(3*bitmap.sum())
        
        matrix2 = np.zeros(self.matrix.shape)
        for i, j in zip(*self.matrix.nonzero()):
            x, y = permutation[i], permutation[j]
            matrix2[x, y] = 1

        mdiff = adjusted_diff(np.absolute((self.matrix - matrix2)).sum(),
                              fix_points, n)
        return (
            - mdiff / n*(n-1)/2  - 10*same_vertices,
            fix_points,
            - mdiff
        )
