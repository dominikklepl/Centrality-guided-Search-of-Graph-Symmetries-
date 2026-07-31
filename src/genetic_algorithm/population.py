import numpy as np
from .individual import Individual, order_crossover, tournament_select, mutate, cyclic_crossover
from .params import CX_ORDER_P, ELITE_SIZE, RANDOM_MUTATION_P


class Population():

    def __init__(self, n, N, fitness, mutation, rng):

        self.n = n    # matrix size
        self.N = N    # number of individuals
        self.fitness = fitness
        self.mutation= mutation
        self.rng = rng

        self.population = []
        for i in range(N):
            self.population.append(Individual(n, rng=self.rng))

        for ind in self.population:
            ind.evaluate(fitness.evaluate)

        self.elitte_size = ELITE_SIZE
        self.elitte = []
        self.pmut = None
        self.thau = 0

    def extract(self, k):
        group = []
        for i in range(k):
            ind = self.population.pop(self.rng.integers(0, len(self.population)))
            group.append(ind)
        return group

    def append(self, group):
        self.population.extend(group)
            
        
    def restart(self):
        for i in range(self.N):
            self.population[i] = Individual(self.n, rng=self.rng)
            self.population[i].evaluate(self.fitness.evaluate)

    def update_elitte(self, elittes):     
        for elitte in elittes:
            same = False
            for e in self.elitte:
                if np.all(e.ind == elitte.ind):
                    same = True
                    break
            if not same:
                self.elitte.append(elitte)


    def run(self, pcx, pmut, steps=1):
        if self.pmut is None:
            self.pmut =pmut 
        for _ in range(steps):
            ret = self.step(pcx)
        return ret
            
    def step(self, pcx):
        new_pop = []
        new_pop.extend(self.elitte)
    
        while len(new_pop) < self.N+len(self.elitte):
            p1 = tournament_select(self.population, rng=self.rng)
            p2 = tournament_select(self.population, rng=self.rng)

            cx = self.rng.choice(
                [order_crossover, cyclic_crossover], p=(CX_ORDER_P, 1 - CX_ORDER_P)
            )
            if self.rng.random() < pcx:
                ch1, ch2 = cx(p1, p2, rng=self.rng)
                ch1.evaluate(self.fitness.evaluate)
                ch2.evaluate(self.fitness.evaluate)
            else:
                ch1, ch2 = p1.copy(), p2.copy()

            for child in ch1, ch2:
                if self.rng.random() < self.pmut:
                    if self.rng.random() < RANDOM_MUTATION_P:# + 0.2*self.thau:
                        mutate(child, rng=self.rng)
                    else:
                        self.mutation.mutate(child, rng=self.rng) #mutation in place
                    child.evaluate(self.fitness.evaluate)
                    
            new_pop.append(ch1)
            new_pop.append(ch2)
        
        self.population = sorted(new_pop, key=lambda x: (x.F2,  -x.F, x.fitness), reverse=True)
        #self.elitte = self.population[:self.elitte_size]
        self.elitte = []
        for i in self.population:
            same = False
            for e in self.elitte:
                if e.fitness != i.fitness or e.F != i.F or e.F2 != i.F2:
                    continue
                if np.all(e.ind == i.ind):
                    same = True
                    break
            if not same:
                self.elitte.append(i.copy())
            if len(self.elitte) >= self.elitte_size // 2:
                break
        
        self.population = sorted(new_pop, key=lambda x: (x.fitness,  x.F2, -x.F), reverse=True)
        #self.elitte = self.population[:self.elitte_size]
        for i in self.population:
            same = False
            for e in self.elitte:
                if np.all(e.ind == i.ind):
                    same = True
                    break
            if not same:
                self.elitte.append(i.copy())
            if len(self.elitte) >= self.elitte_size:
                break
            


        diverse_pop = []
        diverse_pop.append(self.population[0])
        for ind in self.population[1:]:
            last_ind = diverse_pop[-1] 
            if ind.fitness != last_ind.fitness:
                diverse_pop.append(ind)
                continue
            else:
                if np.all(ind.ind == last_ind.ind):
                    continue
                else:
                    diverse_pop.append(ind)
        diversity =  len(diverse_pop)/len(self.population) 
        self.pmut = (1 - diversity)
        return float(-self.population[0].fitness), float(-np.mean([i.fitness for i in self.population]))

