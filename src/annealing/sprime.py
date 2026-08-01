#!/bin/env python3
"""Simulated annealing on S', shared by SA (``sa.py``) and SGSA
(``sa_eigenvector_two_step.py``).

The objective is the fixed-point-normalised symmetry score

    S'(A, P) = ||A - P A P^T||_1 / (n(n-1) - F(P)(F(P)-1)),   F(P) = tr(P)

so that is what the Metropolis criterion has to work on. ``energy()`` and
``move()`` both operate in units of D/4, where D = ||A - P A P^T||_1, so S' is
formed as ``4 * quarter_D / (N(N-1) - F(F-1))``. D is tracked incrementally from
``move()`` exactly as before and F is tracked incrementally by ``check_fp``.

Excluding the identity permutation is what keeps that denominator positive. No
permutation has exactly n-1 fixed points -- fix n-1 images and the last one is
forced -- so F is in {0..n-2} or equals n. Barring the identity therefore gives

    n(n-1) - F(F-1)  >=  n(n-1) - (n-2)(n-3)  =  4n - 6  >  0

strictly positive, with no clamping and no special case. Both variants set
``mfp = n-2``, which excludes the identity and nothing else: partially fixed
permutations remain fully available, as S' intends.

The two variants share this class so they differ only in ``move()``, i.e. in the
proposal distribution, which is what makes SA-vs-SGSA a clean guidance ablation.
"""

import math
import random
import time

import numpy as np


class SPrimeAnnealMixin:
    """Anneal on S'. Mix in ahead of ``Annealer``."""

    def sprime(self, quarter_D):
        """S' of the current state, given D/4."""
        denom = self.N * (self.N - 1) - self.fp * (self.fp - 1)
        return 4.0 * quarter_D / denom

    def anneal(self):
        """Minimise S' by simulated annealing. Returns (best_state, best_S')."""
        if self.Tmin <= 0.0:
            raise ValueError("cooling requires a minimum temperature above zero")

        self.start = time.time()

        Q = self.energy()  # D/4 of the current state
        S = self.sprime(Q)
        prevState, prevQ, prevS = self.copy_state(self.state), Q, S
        self.best_state, self.best_energy = self.copy_state(self.state), S

        step = 0
        since_best = 0
        while step < self.steps and not self.user_exit:
            step += 1
            T = self.Tmax / np.log(5 + step)

            # move() applies the swap and updates self.fp/self.lfp via check_fp;
            # a refused move returns 0 without touching either.
            dQ, a, b = self.move()
            Q = self.energy() if dQ is None else prevQ + dQ
            S = self.sprime(Q)
            dS = S - prevS

            if dS > 0.0 and math.exp(-dS / T) < random.random():
                # Restore. rewire(..., True) puts self.fp back to self.lfp.
                self.rewire(a, b, True)
                self.state = self.copy_state(prevState)
                Q, S = prevQ, prevS
            else:
                prevState, prevQ, prevS = self.copy_state(self.state), Q, S
                if S < self.best_energy:
                    self.best_state = self.copy_state(self.state)
                    self.best_energy = S
                    since_best = 0
            # Counted on every step, accepted or rejected: patience measures
            # moves evaluated without the incumbent improving, and a long run of
            # rejections is exactly the stagnation it exists to catch. See
            # `Annealer.patience` for why SA can take a stopping rule at all.
            since_best += 1
            if self.patience is not None and since_best >= self.patience:
                break

        self.steps_used = step
        self.state = self.copy_state(self.best_state)

        if self.save_state_on_exit:
            self.save_state()

        return self.best_state, self.best_energy
