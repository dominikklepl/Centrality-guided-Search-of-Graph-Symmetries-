import multiprocessing
import time 

import numpy as np
import pickle

# Try using relative imports if these modules are in the same package
from .fitness import max_fixed_points
from .population import Population
from . import params
from ..utils.cluster import available_cores

# Genetic algorithm parameters, read from params.py, which defaults each one to
# the value that was hardcoded here. GA and SGGA share the module, so a search
# that sets these moves both arms together and the two keep differing only in
# guidance.
N = params.N        # size of populations
k = params.ISLANDS  # number of populations

PCX = params.PCX    # Crossover probability
PMUT = params.PMUT  # Mutation probability
steps = params.STEPS  # Steps per generation

class SimpleFitness:
    def __init__(self, filename, sim):
        """Initialize fitness calculator without centrality guidance."""
        with open(filename, "rb") as f:
            source = pickle.load(f)

        self.matrix = source[sim]

        # See Fitness.__init__ -- evaluate() is the innermost loop, so its
        # scratch arrays are allocated once here.
        self._identity = np.arange(self.matrix.shape[0])
        self._inverse = np.empty(self.matrix.shape[0], dtype=int)

    def evaluate(self, individual):
        """Returns fitness value based purely on matrix difference.
        Returns tuple of three values:
        1. minus fitness (difference of two matrices)
        2. number of fixed points
        3. minus fitness (difference of two matrices only)
        """
        permutation = individual

        n, _ = self.matrix.shape

        # Count fixed points (nodes that remain in the same position)
        identity = self._identity
        fix_points = (permutation == identity).sum()

        # Same bound as the guided fitness -- see fitness.max_fixed_points.
        if fix_points > max_fixed_points(n):
            return -1000000, fix_points, -1000000

        # Permuted matrix P A P^T, by inverse-permutation indexing. Identical
        # to the nonzero loop it replaces for the 0/1 graphs in data/, and the
        # same rewrite is applied to the guided Fitness so that neither arm
        # gains an advantage from it. See fitness.Fitness.evaluate.
        inverse = self._inverse
        inverse[permutation] = identity
        matrix2 = self.matrix[np.ix_(inverse, inverse)]

        # Matrix difference -- the quantity this variant optimises.
        mdiff = np.absolute((self.matrix - matrix2)).sum()

        return (
            - mdiff,
            fix_points,
            - mdiff
        )

class SimpleMutation:
    def __init__(self):
        """Simple mutation operator without centrality guidance."""
        pass
        
    def mutate(self, ind, rng):
        """Randomly swap two positions."""
        pos1, pos2 = rng.choice(ind.n, size=2, replace=False)
        ind.ind[pos1], ind.ind[pos2] = ind.ind[pos2], ind.ind[pos1]

def run(pop):
    return pop.run(PCX, PMUT, steps=steps), pop

def islands(sourcename, sim, rng):
    """Run genetic algorithm with island model without centrality guidance."""
    
    f = SimpleFitness(sourcename, int(sim))
    print(f"Matrix shape: {f.matrix.shape}")
    
    n = len(f.matrix)
    
    # Create simple mutation operator (no centrality guidance)
    mutation = SimpleMutation()

    # Get independent random generators
    child_rngs = rng.spawn(k) 

    # Create populations
    populations = []
    for i in range(k):
        pop = Population(n, N, f, mutation, rng=child_rngs[i])
        populations.append(pop)

    fitnesses = [ind.fitness for ind in populations[0].population]
    print(f"Initial population - Max fitness: {max(fitnesses)}, Mean fitness: {np.mean(fitnesses)}")

    # Create multiprocessing pool: one worker per island, capped at the cores
    # we actually hold (cpu_count() reports 64 on umbriel whatever we asked for)
    pool = multiprocessing.Pool(min(k, available_cores()))
    gen = 0
    last_best = None
    best_ind = None
    stay_same = 0
    stay_same_thau = 0
    time_to_sol = 0
    
    while True:
        # Run population evolution in parallel
        ret = pool.map(run, populations)
        ret = list(ret)
        populations = [x[1] for x in ret]
        results = [x[0] for x in ret]
        print(f"Generation {gen}: {results}", flush=True)
        gen += steps

        # Exchange elites between populations
        elittes = [pop.elitte for pop in populations]
        for i, e in enumerate(elittes):
            for j, pop in enumerate(populations):
                if i != j:
                    pop.update_elitte(e)

        # Find best individual
        elitte_individuals = [i for e in elittes for i in e]
        if best_ind is not None:
            elitte_individuals.append(best_ind)

        inds = sorted(elitte_individuals, key=lambda x: (x.F2, x.fitness, -x.F), reverse=True)
        print(f"RESULT: fitness={inds[0].fitness}, fixed_points={inds[0].F}, mdiff={inds[0].F2}")
        
        # Debug output of best permutation
        print("Best permutation:", end=" ")
        for x in inds[0].ind:
            print(x, end=" ")
        print()
        
        best = (inds[0].fitness, inds[0].F, inds[0].F2)
        best_ind_candidate = inds[0]
        
        # Check if solution found (matrix difference is 0)
        if inds[0].F2 == 0:
            print("Solution found.")
            return time.time(), inds[0].ind

        # Handle convergence and population management
        if best == last_best:
            print(f"No progress for {stay_same} generations")
            stay_same += 1
            stay_same_thau += 1
            
            for pop in populations:
                pop.thau = 0.1*stay_same_thau/10
                
            if stay_same == params.STAGNATION_LIMIT:
                print(f"No progress after {params.STAGNATION_LIMIT} generations. Exiting.")
                return time_to_sol, best_ind.ind

            if stay_same % params.RESTART_PERIOD == 0:
                # Restart populations but keep unique elites
                print("Restarting populations.")
                stay_same_thau = 0
                for pop in populations:
                    pop.restart()
                    
                all_elitte = []
                for pop in populations:
                    elittes = pop.elitte
                    pop.elitte = []
                    for elitte in elittes:
                        same = False
                        for e in all_elitte:
                            if e.fitness != elitte.fitness or e.F != elitte.F or e.F2 != elitte.F2:
                                continue
                            if np.all(e.ind == elitte.ind):
                                same = True
                                break
                        if not same:
                            all_elitte.append(elitte)

                print(f"Unique elites: {len(all_elitte)}")
                i = 0
                for pop in populations:
                    pop.elitte = [] 
                for elitte in all_elitte:
                    populations[i].elitte.append(elitte)
                    i += 1
                    if i >= len(populations):
                        i = 0
            else:
                # Mix populations
                print("Mixing populations.")
                kk = N // 3
                groups = []
                for pop in populations: 
                    group = pop.extract(kk)
                    groups.append(group)
                for i, pop in enumerate(populations):
                    pop.append(groups[(i+1) % k])
                    
        elif last_best is None or (best[2] > last_best[2] or
              (best[2] == last_best[2] and best[0] > last_best[0]) or
              (best[2] == last_best[2] and best[0] == last_best[0] and best[1] < last_best[1])):
            print("Improvement detected.")
            last_best = best    
            stay_same = 0
            best_ind = best_ind_candidate
            time_to_sol = time.time()
        else:
            print(best)
            print(last_best)
            raise ValueError("Problem in fitness comparison logic")
            
    return time_to_sol, best_ind.ind
