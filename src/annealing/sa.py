
import random
import numpy as np
from .annealer import Annealer
from .sprime import SPrimeAnnealMixin
from ..utils.objective import restart_key

class SymmetryAproximator(SPrimeAnnealMixin, Annealer):
    def __init__(self, state, A, B, mfp):
        self.N, self.mfp, self.lfp, self.fp = A.shape[0], mfp, 0, 0
        self.A = self.B = A
        if B is not None:
            self.B = B
        self.iNeighbor, self.dNeighbor = [], [set() for _ in range(self.N)]
        for i in range(self.N):
            neigh = set()
            for j in range(self.N):
                if A[j,i] == 1 and i != j:
                    neigh.add(j)
            self.iNeighbor.append(neigh)

        for i, s in enumerate(state):
            neigh = []
            for j in range(self.N):
                if self.B[j,i] == 1:
                    neigh.append(j)
                    self.dNeighbor[s].add(state[j])
        super(SymmetryAproximator, self).__init__(state)  # important!

    # compute dE for vertex swap
    def diff(self, a, aN, b, bN):
        c = len(self.iNeighbor[a].symmetric_difference(aN))
        d = len(self.iNeighbor[b].symmetric_difference(bN))
        return c+d


    # compute 1/4 ||A - pAp^T|| for given p, A
    def energy(self):
        n, m = self.A.shape[0], self.A.shape[1]
        B = self.B[:, self.state]
        diff = 0
        for r in range(n):
            v = self.state[r]
            for c in range(m):
                diff += abs(B[v,c] - self.A[r,c])
        return diff/4
    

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
        self.dNeighbor[ida], self.dNeighbor[idb] = \
            self.dNeighbor[idb], self.dNeighbor[ida]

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
        if temp > self.mfp:
            return False
        self.lfp = self.fp
        self.fp = temp
        return True
        

    def move(self):
        a = random.randint(0, len(self.state) - 1)
        b = random.randint(0, len(self.state) - 1)

        # check_fp enforces trace(P) <= mfp; with mfp = N-2 that bars the
        # identity permutation and nothing else. See sprime.py.
        if self.check_fp(a,b):
            # compute initial energy
            ida, idb = self.state[a], self.state[b]
            aN, bN = self.dNeighbor[ida], self.dNeighbor[idb]
            initial = self.diff(ida, aN, idb, bN) 
            self.rewire(a,b,False)
            # update permutation
            self.state[a], self.state[b] = self.state[b], self.state[a]
            aN, bN = self.dNeighbor[ida], self.dNeighbor[idb]
            after = self.diff(ida, aN, idb, bN)
            return (after-initial)/2, a, b
        return 0, a, b

# True if the permutation has at least one fixed point
def check(perm):
    for i, v in enumerate(perm):
        if i == v:
            return True
    return False

def count_fp(perm):
    return sum(1 for i, v in enumerate(perm) if i == v)

def annealing(a, b=None, temp=1, steps=20000, runs=1, fp=None, patience=None,
              stats=None):
    """Approximate the symmetry of `a` by simulated annealing on S'.

    `fp` is the maximum number of fixed points allowed. The default N-2 excludes
    only the identity permutation, which is what keeps the S' denominator
    positive; pass 0 to reproduce the trace(P)=0 restriction of Liu et al.

    `patience` stops a run after that many consecutive moves without improving
    the incumbent best; `None` runs the full `steps` count, which is what every
    published result did. See `Annealer.patience` for why SA can take a stopping
    rule at all despite `steps` appearing in no other part of its schedule.

    `stats`, if a dict is passed, receives `steps_used` (summed over runs) and
    `steps_offered` (`runs * steps`) -- the evidence that the cap was high enough
    to be irrelevant, matching the contract of `src/tabu/tabu.py:robust_tabu`.
    """
    best_state, best_energy, best_key = None, None, None
    N = len(a)
    mfp = N - 2 if fp is None else fp
    total_used = 0
    for _ in range(runs):
        perm = np.random.permutation(N)
        # start from a permutation without fixed points
        while check(perm):
            perm = np.random.permutation(N)
        SA = SymmetryAproximator(list(perm), a, b, mfp)
        SA.Tmax = temp
        # Tmin only guards the cooling schedule; scale it with Tmax so the guard
        # stays meaningful now that dS' (and hence the useful temperature) is of
        # order 1e-3 rather than the integer-valued dD the old code annealed on.
        SA.Tmin = 0.01 * temp
        SA.steps = steps
        SA.patience = patience
        SA.copy_strategy = 'slice'
        state, _ = SA.anneal()
        total_used += SA.steps_used
        # recomputed from scratch rather than trusting the incremental value
        fps = count_fp(state)
        e = 4 * SA.energy() / (N*(N-1) - fps*(fps-1))
        # Non-degenerate restarts first, then score; see
        # src/utils/objective.py:restart_key and docs/selection_protocol.md.
        key = restart_key(e, fps, N)
        if best_key is None or key < best_key:
            best_state, best_energy, best_key = state, e, key
    if stats is not None:
        stats["steps_used"] = total_used
        stats["steps_offered"] = runs * steps
    return best_state, best_energy
