import pickle
import networkx as nx
import numpy as np

LARGE_NUMBER = 1000000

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

        # let's allow only n/2 fix points
        fix_points =  (permutation == range(n)).sum()
        if fix_points > n/2:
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

        mdiff = np.absolute((self.matrix - matrix2)).sum()
        return (
            - mdiff / n*(n-1)/2  - 10*same_vertices,
            fix_points,
            - mdiff
        )
