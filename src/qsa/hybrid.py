"""SGQSA-A -- quadratic symmetry approximation that picks its own guidance.

The guided-bandit arm of the QSA family; the argument is the one made at length
in `src/tabu/hybrid.py`. What differs is where guidance enters. QSA is a
relaxation, not a neighbourhood search, so there are no move proposals to bias:
guidance is a linear term `-<G, P>` added to the relaxed objective, with
`G = centrality_weight * mean(|grad|) * M / mean(M)` (see `QSA.solve`). That
gives the same two axes every other family has --

* `centrality_weight` -- how strongly the deformed objective is followed. Zero
  reproduces the unguided solver exactly, which is what makes the plain arm here
  the same code path rather than a separate class.
* `centrality_division_constant` -- how peaked the similarity matrix is. The
  flat limit `M -> ones` is *exactly* inert for QSA (a uniform matrix shifts
  every assignment equally and `<ones, R> = 0`), so this axis genuinely varies
  the shape of the guidance and not its strength.

-- and the default arm set spans both.

A restart here is an initialisation draw, not a random walk, so `init_method`
matters to the bandit in a way it does not to SA or TS: barycenter
initialisation is deterministic, every pull under it would return the identical
answer per arm, and every exploiting restart would be spent recomputing a known
number. It is refused rather than silently wasted -- the hybrid's search space
must offer the two random inits only.

The budget check counts `runs * max_iter`. Frank-Wolfe stops on `tol` long
before `max_iter`, which is a nominal cap in this codebase, so the honest
statement is that the *restart* budget is what this arm shares with plain QSA
and the per-restart cap is identical between them. `iterations_used` is not
recoverable from `QSA.solve`, which returns only `(P, time)`; the wall-clock sum
is recorded in `stats` instead so a reviewer can check the arms were not handed
different compute.
"""

import numpy as np

from .opt import QSA
from ..utils.bandit import POLICIES, check_budget, run_bandit  # noqa: F401
from ..utils.objective import (
    guidance_matrices,
    hungarian_decode_feasible,
    objective,
    restart_key,
)

#: The default arm set, as `(name, centrality_weight, division_scale)`.
#: `division_scale` multiplies the caller's `centrality_division_constant`, so
#: the arms differ in matrix peakedness without knowing what scale the tuned
#: matrix is on. Weight 0 is the plain arm and must stay first -- ties in the
#: selector go to the lowest index, and "guidance does not help here" is the
#: conservative default.
DEFAULT_ARMS = (
    ("plain", 0.0, 1.0),
    ("guide_lo", 0.1, 1.0),
    ("guide_hi", 1.0, 1.0),
    ("peaked", 1.0, 0.1),
)

#: Initialisations that actually differ between restarts. Barycenter does not.
STOCHASTIC_INITS = ("random_permutation", "random_doubly_stochastic")


def build_arms(specs, A, centrality_type, division_constant, weights):
    """Resolve arm specifications to `(name, weight, similarity matrix)`.

    One matrix build per distinct `division_scale`, cached; the plain arm carries
    none. Matrices come back at unit mean from `guidance_matrices`, which is what
    makes `centrality_weight` mean the same thing across arms and blends.
    """
    cache = {}
    out = []
    for name, weight, scale in specs:
        if weight < 0:
            raise ValueError(f"centrality_weight must be >= 0, got {weight} "
                             f"for arm {name!r}")
        if weight == 0.0:
            out.append((name, 0.0, None))
            continue
        dc = division_constant * scale
        if dc not in cache:
            cache[dc] = guidance_matrices(
                np.asarray(A, dtype=float), centrality_type, 1, weights, dc)[0]
        out.append((name, weight, cache[dc]))
    return out


def hybrid_qsa(A, c=1.0, max_iter=100_000, tol=1e-8, runs=8,
               init_method="random_doubly_stochastic",
               centrality_type="eigenvector", division_constant=1.0,
               weights=None, stats=None, arms=DEFAULT_ARMS, policy="racing",
               r0_frac=0.5, ucb_c=1.0, budget=None, iter_budget=None,
               seed=None, arm_log=None):
    """Frank-Wolfe QSA that selects its guidance from observed S'.

    One pull is one restart from a fresh random initialisation, so rewards are
    stationary; see `src.utils.bandit`.

    `centrality_type` must name a single measure or be `"mixture"`; `"all"` is
    refused for the reason given in `src/tabu/hybrid.py` -- a matrix that varies
    per pull is a second axis the bandit cannot separate from the arm.

    `budget` asserts `runs * max_iter`, which is *nominal* here: Frank-Wolfe
    stops on `tol` decades below the cap, so the product bounds nothing and more
    restarts would simply be more compute. `iter_budget` is the hard version, a
    ceiling on the Frank-Wolfe iterations actually spent across all pulls, taken
    from the iteration count `QSA.solve` now returns. Each pull is truncated to
    what remains and the schedule ends when nothing does, exactly as in
    `src/annealing/hybrid.py`. Pass it whenever the comparison against plain QSA
    has to hold; without it the arm is only restart-equalised.

    Returns `(P, s_prime)` with `P` the rounded permutation matrix, so the caller
    scores S the way `run_qsa.py` already does.
    """
    if centrality_type == "all":
        raise ValueError(
            "hybrid_qsa needs one similarity matrix; 'all' varies the matrix "
            "per restart, which is a second per-pull axis the bandit cannot "
            "separate from the arm. Name a measure or pass 'mixture'."
        )
    if init_method not in STOCHASTIC_INITS:
        raise ValueError(
            f"init_method {init_method!r} is deterministic, so every restart of "
            f"an arm returns the same answer and the bandit has nothing to "
            f"select on. Use one of {STOCHASTIC_INITS}."
        )
    check_budget(budget, runs, max_iter, unit="max_iter")

    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    built = build_arms(arms, A, centrality_type, division_constant, weights)
    k = len(built)

    totals = {"restarts": runs, "iterations_offered": runs * max_iter,
              "iterations_used": 0, "solve_seconds": 0.0}
    tracker = {"best": None, "key": None}

    def remaining():
        return (None if iter_budget is None
                else int(iter_budget) - totals["iterations_used"])

    def pull(t, a):
        name, weight, M = built[a]
        left = remaining()
        cap = max_iter if left is None else min(max_iter, left)
        # One solver class for both arms: `centrality_weight = 0` with `M = None`
        # is the unguided solver exactly (asserted in tests/test_qsa.py), so the
        # plain arm here is the plain method and not a re-implementation of it.
        solver = QSA(max_iter=cap, tol=tol,
                     rng=None if seed is None else seed + t, verbose=0)
        result = solver.solve(A=A, c=c, P0=init_method, M=M,
                              centrality_weight=weight)
        totals["solve_seconds"] += float(result.get("time", 0.0))
        totals["iterations_used"] += int(result.get("iterations", 0))

        # Same rounding the plain and guided runners use, so the arms are not
        # separated by how their relaxation was discretised.
        P = hungarian_decode_feasible(result["P"])
        s_prime = objective(A, P, "sprime")

        if arm_log is not None:
            arm_log.append((t, name, float(s_prime)))

        fps = int(round(float(np.trace(P))))
        rk = restart_key(s_prime, fps, n)
        if tracker["key"] is None or rk < tracker["key"]:
            tracker["best"], tracker["key"] = (P, s_prime), rk
        return s_prime

    outcome = run_bandit(
        k, runs, pull, policy=policy, r0_frac=r0_frac, ucb_c=ucb_c,
        # Ends the schedule rather than running a zero-iteration solve, so no
        # pull is reported that was not paid for.
        should_stop=None if iter_budget is None else (lambda t: remaining() <= 0),
    )

    if stats is not None:
        stats.update(totals)
        stats["iter_budget"] = iter_budget
        stats["restarts"] = sum(outcome["pulls"])
        stats["arm_pulls"] = {built[i][0]: outcome["pulls"][i] for i in range(k)}
        stats["arm_best"] = {built[i][0]: outcome["best_s"][i] for i in range(k)}
        stats["selected_arm"] = built[outcome["selected"]][0]
    if tracker["best"] is None:
        raise ValueError(
            f"no restart ran: iter_budget={iter_budget} left nothing to spend")
    return tracker["best"]
