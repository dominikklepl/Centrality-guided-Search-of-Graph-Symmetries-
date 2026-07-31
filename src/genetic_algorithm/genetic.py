import secrets
import multiprocessing
import time 

import click
import numpy as np


# Try using relative imports if these modules are in the same package
from .individual import Mutation
from .fitness import Fitness
from .population import Population
from . import params
from ..utils.cluster import available_cores

# Alternatively, if the modules are in the same directory but not in a package:
# import individual
# import fitness
# import population
# from individual import Mutation
# from fitness import Fitness
# from population import Population


# Read from src/genetic_algorithm/params.py, which defaults every one of them to
# the value that was hardcoded here. The names are kept because run_genetic*.py
# and scripts/hyperopt_ga.py import `k` from this module.
N = params.N        # size of populations
k = params.ISLANDS  # number of populations

PCX = params.PCX
PMUT = params.PMUT
steps = params.STEPS


def run(pop):
    return pop.run(PCX, PMUT, steps=steps), pop

@click.command()
@click.argument('sourcename')
@click.argument('sim')
@click.option('--seed', default=None, type=int)
def main(sourcename, sim, seed):

    if seed is None:
        seed = secrets.randbits(128)

    print(f"Random seed: {seed}")

    rng = np.random.default_rng(seed)
    
    s = time.time()
    t, best_solution = islands(sourcename, sim, rng=rng)
    e = time.time()

    print(f"Computation time: {e-s:.2f}s. Solution found in: {t-s:.2f}s.")
    
    return best_solution

    
def islands(sourcename, sim, rng):

    f = Fitness(sourcename, int(sim))
    print(f.matrix)

    global n
    n = len(f.matrix)
    
    mutation = Mutation(
        f.matrix.sum(axis=1),
        f.centralities2
    )

    # get independent random generators
    child_rngs = rng.spawn(k) 

    populations = []
    for i in range(k):
        pop = Population(n, N, f, mutation, rng=child_rngs[i])
        populations.append(pop)

    fitnesses = [ind.fitness for ind in pop.population]
    print(max(fitnesses), np.mean(fitnesses))

    # One worker per island, but never more workers than cores we actually
    # hold: cpu_count() reports 64 on umbriel regardless of the allocation.
    pool = multiprocessing.Pool(min(k, available_cores()))
    gen = 0
    last_best = None
    best_ind = None
    stay_same = 0
    stay_same_thau = 0
    time_to_sol = 0
    
    while True:

        ret = pool.map(run, populations)
        ret = list(ret)
        populations = [x[1] for x in ret]
        results = [x[0] for x in ret]
        print(gen, ":", results, flush=True)
        gen += steps

        if True: # gen % 100 == 0:
            elittes = [pop.elitte for pop in populations]
            for i, e in enumerate(elittes):
                for j, pop in enumerate(populations):
                    if i != j:
                        pop.update_elitte(e)

            elitte_individuals = [ i for e in elittes for i in e]
            if best_ind is not None:
                elitte_individuals.append(best_ind)

            inds = sorted(elitte_individuals, key=lambda x: (x.F2, x.fitness, -x.F), reverse=True)
            print("RESULT:", inds[0].fitness, inds[0].F, inds[0].F2)
            for x in inds[0].ind:
                print(x, end=" ")
            print()
            best = (inds[0].fitness, inds[0].F, inds[0].F2)
            best_ind_candidate = inds[0]
            if inds[0].F2 == 0:
                print("Solution found.")
                return time.time(), inds[0].ind

            
            if best == last_best:
                print("stay_same", stay_same)
                stay_same += 1
                stay_same_thau += 1
                for pop in populations:
                    pop.thau = 0.1*stay_same_thau/10
                if stay_same == params.STAGNATION_LIMIT:
                    print(" No progress. Exiting. ")
                    return time_to_sol, best_ind.ind # END OF THE WHOLE THING
                if stay_same % params.RESTART_PERIOD == 0:
                    # restarting
                    print("Restarting.")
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

                    print("LEN", len(all_elitte))
                    i = 0
                    for pop in populations:
                        pop.elitte = [] 
                    for elitte in all_elitte:
                        populations[i].elitte.append(elitte)
                        i += 1
                        if i >= len(populations):
                            i = 0
                else:
                    print("Mixing populations.")
                    # mix populations somehow
                    kk = N // 3
                    groups = []
                    for pop in populations: 
                        group = pop.extract(kk)
                        groups.append(group)
                    for i, pop in enumerate(populations):
                        pop.append(groups[ (i+1) % k])
                        
            elif last_best is None or (best[2] > last_best[2] or
                  (best[2] == last_best[2] and best[0] > last_best[0]) or
                  (best[2] == last_best[2] and best[0] == last_best[0] and best[1] < last_best[1])):
                print("Change detected.")
                last_best = best    
                stay_same = 0
                best_ind = best_ind_candidate
                time_to_sol = time.time()
            else:
                print(best)
                print(last_best)
                raise ValueError("Problem ... ")
            
    return time_to_sol, best_ind.ind


        
# @click.command()
# @click.argument('sourcename')
# def single(sourcename):
#     f = Fitness(sourcename)
#     print(f.matrix)
#
#     pop = Population(n, N, f, None)
#     gen = 0
#     while True:
#
#         ret = run(pop)
#        
#         print(gen, ":", ret)
#         gen += 100
#
#         if gen % 1000 == 0: 
#             inds = sorted([ i for i in pop.elitte], key=lambda x: x.fitness, reverse=True)
#             print(inds[0].fitness, inds[0].F)
#             print(inds[0].ind)
    
if __name__ == "__main__":

    main()
#    single()
