"""SGBASIN-A -- BASIN that picks its own guidance, per instance.

The guided-bandit arm of the BASIN family; the argument is the one made at length
in `src/tabu/hybrid.py`. BASIN is gradient descent on a bilinear low-rank
factorisation of the relaxed permutation, so -- as with QSA and unlike TS and SA
-- guidance cannot act on move proposals. It is a reward term in the loss,
`-w * mean(P_soft * M_hat)` with `M_hat = M / mean(M)` (see
`BASIN._compute_loss`), which gives the same two axes as everywhere else:

* `centrality_loss_weight` -- how strongly the deformed loss is followed. Zero
  makes the term vanish, so the plain arm is the plain method rather than a
  re-implementation of it.
* `centrality_division_constant` -- how peaked the similarity matrix is. Its
  flat limit contributes exactly `-w` regardless of `P_soft` (softmax rows sum
  to one), i.e. it is inert as a gradient, so this axis varies the shape of the
  guidance and not its strength.

What is deliberately not an arm is anything that is not guidance: embedding
dimension `m`, learning rate, `beta`, the penalty weights. Racing over those
would be hyperparameter search executed per instance at evaluation time, which
is a different (and much stronger) claim than the one this paper makes, and it
would not be comparable at equal budget with a tuned static arm. Every arm here
holds the tuned BASIN configuration fixed and differs only in the guidance.

One restart is one pull. `BASIN.reset()` reinitialises S and T from the arm's
seed, so restarts are independent draws and the rewards are stationary.
"""

import numpy as np

from .opt import multi_restart  # noqa: F401  (re-exported for symmetry)
from ..utils.bandit import POLICIES, check_budget, run_bandit  # noqa: F401
from ..utils.objective import guidance_matrices, restart_key

#: The default arm set, as `(name, centrality_weight, division_scale)`, matching
#: `src/qsa/hybrid.py`. Weight 0 is the plain arm and must stay first: ties in
#: the selector go to the lowest index, and "guidance does not help here" is the
#: conservative default.
DEFAULT_ARMS = (
    ("plain", 0.0, 1.0),
    ("guide_lo", 0.1, 1.0),
    ("guide_hi", 1.0, 1.0),
    ("peaked", 1.0, 0.1),
)


def build_arms(specs, A, centrality_type, division_constant, weights):
    """Resolve arm specifications to `(name, weight, torch matrix or None)`.

    One matrix build per distinct `division_scale`, cached and converted to torch
    once; the plain arm carries none. Matrices come back at unit mean from
    `guidance_matrices`, which is the scale `_compute_loss` expects.
    """
    import torch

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
            M = guidance_matrices(
                np.asarray(A, dtype=float), centrality_type, 1, weights, dc)[0]
            cache[dc] = torch.tensor(M, dtype=torch.float32)
        out.append((name, weight, cache[dc]))
    return out


def hybrid_basin(optimizer, A=None, runs=8, centrality_type="eigenvector",
                 division_constant=1.0, weights=None, stats=None,
                 arms=DEFAULT_ARMS, policy="racing", r0_frac=0.5, ucb_c=1.0,
                 budget=None, iter_budget=None, seed=None, arm_log=None):
    """BASIN that selects its guidance from observed S'.

    `optimizer` is a constructed `BASIN`, exactly as `multi_restart` takes one,
    so the tuned configuration is built by the caller and this function never
    touches anything but the guidance. `A` defaults to the optimiser's own
    adjacency matrix and exists only for callers that keep the two apart.

    `centrality_type` must name a single measure or be `"mixture"`; `"all"` is
    refused for the reason given in `src/tabu/hybrid.py`.

    `budget`, when given, is asserted against `runs * optimizer.max_iter`. That
    is *nominal*: BASIN stops on `early_stopping_patience`, usually well short of
    the cap, so the product bounds nothing and more restarts would simply be more
    gradient steps. `iter_budget` is the hard version -- a ceiling on the steps
    actually spent across all pulls, read from `BASIN.iters_used`. Each pull's
    `max_iter` is truncated to what remains and the schedule ends when nothing
    does, as in `src/annealing/hybrid.py`. The optimiser's own `max_iter` is
    restored before returning, since the caller owns that object.

    Returns `(P_best, S_best, all_runs)`, the contract of
    `src.basin.opt.multi_restart`, so the runners can swap one for the other.
    """
    if centrality_type == "all":
        raise ValueError(
            "hybrid_basin needs one similarity matrix; 'all' varies the matrix "
            "per restart, which is a second per-pull axis the bandit cannot "
            "separate from the arm. Name a measure or pass 'mixture'."
        )
    check_budget(budget, runs, int(optimizer.max_iter), unit="max_iter")

    A_orig = optimizer.A_orig if A is None else np.asarray(A, dtype=float)
    n = A_orig.shape[0]
    built = build_arms(arms, A_orig, centrality_type, division_constant, weights)
    k = len(built)

    # Derived exactly as `multi_restart` derives them, so a hybrid run and a
    # plain run started from the same seed draw the same initialisations.
    if seed is not None:
        np.random.seed(seed)
        restart_seeds = np.random.randint(0, 2**32, size=runs)
    else:
        restart_seeds = [None] * runs

    all_runs = []
    tracker = {"best": None, "key": None}
    max_iter = int(optimizer.max_iter)
    totals = {"iterations_used": 0}

    def remaining():
        return (None if iter_budget is None
                else int(iter_budget) - totals["iterations_used"])

    def pull(t, a):
        name, weight, M = built[a]
        left = remaining()
        optimizer.max_iter = max_iter if left is None else min(max_iter, left)
        if restart_seeds[t] is not None:
            optimizer.seed = restart_seeds[t]
        # The weight is the arm. Setting it on the instance rather than passing
        # it keeps `fit` and `_compute_loss` untouched, so the guided and plain
        # arms here are the same code path the static arms already run.
        optimizer.centrality_loss_weight = float(weight)
        optimizer.reset()

        P, _, S_value = optimizer.fit(M)
        totals["iterations_used"] += int(getattr(optimizer, "iters_used", 0))
        all_runs.append((P, S_value))

        _, s_prime = optimizer.score(P, A_orig)
        fps = int(round(float(np.trace(P))))

        if arm_log is not None:
            arm_log.append((t, name, float(s_prime)))

        rk = restart_key(s_prime, fps, n)
        if tracker["key"] is None or rk < tracker["key"]:
            tracker["best"], tracker["key"] = (P, S_value), rk
        return s_prime

    try:
        outcome = run_bandit(
            k, runs, pull, policy=policy, r0_frac=r0_frac, ucb_c=ucb_c,
            # Ends the schedule rather than running a zero-step restart, so no
            # pull is reported that was not paid for.
            should_stop=(None if iter_budget is None
                         else (lambda t: remaining() <= 0)),
        )
    finally:
        optimizer.max_iter = max_iter

    if stats is not None:
        stats["restarts"] = sum(outcome["pulls"])
        stats["iterations_used"] = totals["iterations_used"]
        stats["iter_budget"] = iter_budget
        stats["iterations_offered"] = runs * max_iter
        stats["arm_pulls"] = {built[i][0]: outcome["pulls"][i] for i in range(k)}
        stats["arm_best"] = {built[i][0]: outcome["best_s"][i] for i in range(k)}
        stats["selected_arm"] = built[outcome["selected"]][0]

    if tracker["best"] is None:
        raise ValueError(
            f"no restart ran: iter_budget={iter_budget} left nothing to spend")
    P_best, S_best = tracker["best"]
    return P_best, S_best, all_runs
