"""SGTS-A -- a taboo search that picks its own guidance, per instance.

The reason this exists is a measurement, not a preference. Centrality guidance
helps a taboo search on some graph families and hurts it on others, and the
optimal setting differs in *sign* between them. On the modular mirror
(`src/data/modular_mirror.py`, 500-run sweep) guidance wins on every
cell -- 60-100% of graphs, median S' cut by up to 0.051 -- while on BA and ER
every guided arm loses, up to +0.024 on BA d=0.40 with a 0% win rate. Worse for
any fixed configuration, the *best* guided arm is not even stable within the
modular mirror: `bias_strength` 1.0 is best at d=0.40 pert4, `mask@0.25` at
d=0.40 pert8, and 0.25 at d=0.15 pert16.

A single tuned scalar therefore cannot express the guidance. What it returns is
a composition-weighted compromise over whatever happens to be in
`data/training/` -- which is exactly what the published SGTS configuration is:
`candidate_fraction` 0.96 and `bias_strength` 0.011, i.e. both channels switched
off, the correct answer for a training set of BA + ER + LRM and a statement
about that training set rather than about centrality.

So the guidance is chosen per instance instead of per corpus. The choice needs
no family label, no held-out set and no model of the graph, because the quantity
that decides it -- S' -- is directly observable at the end of every restart. The
search spends part of its restart budget comparing guidance configurations on
the instance in front of it and the rest exploiting whichever led.

Two things this must not become, both of which the design guards against:

* Best-of-k-runs in disguise. Running four configurations and keeping the
  best is trivially better than running one, given four times the budget. Every
  comparison here is at equal *total* iterations -- `runs * iterations` -- never
  equal restarts, and `budget` makes that checkable rather than a claim in a
  caption. If plain TS at `k x` the restarts matches this, this contributes
  nothing and should be dropped.
* A tuned selector. The policies below have one hyperparameter each.
  Anything more and the adaptivity would be doing less work than the tuning of
  the adaptivity.

The mechanics are almost entirely `robust_tabu`'s. `guidance` and `bias` are
already per-call arguments, and `tabu_centrality.guided_tabu` already runs one
restart per call in a loop and picks across them with `restart_key`. What
changes is only *which* configuration each restart gets -- a schedule, not a
search.
"""

import numpy as np

from .tabu import robust_tabu
from .tabu_centrality import (
    make_gain,
    make_guidance,
    mixture_similarity,
    similarity_matrix,
)
from ..utils.bandit import POLICIES, check_budget, normalise_reward, run_bandit
from ..utils.objective import restart_key

#: The default arm set, as `(name, guidance_mode, candidate_fraction,
#: bias_strength)`. `None` is the plain arm -- it has to be in the set, because
#: "guidance does not help here" is the correct answer on BA and ER and the
#: selector can only reach it if it is reachable.
#:
#: Mask is included despite being the mechanism with the unrecoverable failure
#: mode (an excluded optimum cannot be found later). The five-arm sweep is the
#: reason: mask@0.25 is the single best arm on MMM pert8 d=0.40 and tied-best at
#: pert16 d=0.40, so excluding it on mechanism grounds would have thrown away
#: the best available configuration on two of six cells. Which mechanism wins is
#: itself instance-dependent, which is the finding, not a wrinkle in it.
DEFAULT_ARMS = (
    ("plain", None, 1.0, 0.0),
    ("bias_lo", "bias", 1.0, 0.1),
    ("bias_hi", "bias", 1.0, 1.0),
    ("mask", "mask", 0.25, 0.0),
)

def build_arms(specs, M):
    """Turn arm specifications into `robust_tabu` keyword dicts.

    Kept separate from the schedule so the tuning script can hand in arms built
    from trial parameters without duplicating what a "mask arm" or a "bias arm"
    means.
    """
    out = []
    for name, mode, frac, strength in specs:
        if mode not in (None, "mask", "bias", "both"):
            raise ValueError(f"unknown guidance_mode {mode!r} for arm {name!r}")
        out.append((name, dict(
            guidance=make_guidance(M, frac) if mode in ("mask", "both") else None,
            bias=make_gain(M) if mode in ("bias", "both") else None,
            bias_strength=strength if mode in ("bias", "both") else 0.0,
        )))
    return out


#: The reward map and the allocation policy now live in `src.utils.bandit`, so
#: the four guided-bandit arms share one selector rather than four copies of it.
#: Kept as a name here because this module's tests and probe import it.
_normalise = normalise_reward


def hybrid_tabu(A, iterations=10000, tenure_lo=0.9, tenure_hi=1.1, runs=8,
                centrality_type="eigenvector", beta=0.1, weights=None,
                fp=None, seed=None, patience=None, stats=None,
                arms=DEFAULT_ARMS, policy="racing", r0_frac=0.5, ucb_c=1.0,
                budget=None, arm_log=None):
    """Robust taboo search that selects its guidance from observed S'.

    One pull is one restart. Restarts begin from a fresh random permutation, so
    an arm's rewards are independent draws from a fixed distribution and the
    bandit problem is stationary -- no discounting, no sliding window, and the
    textbook UCB1 bound applies as stated. This is the reason the pull is a whole
    restart rather than a segment of one: segmenting would let arms inherit each
    other's progress, make later pulls systematically less rewarding than earlier
    ones, and quietly turn a stationary problem into a non-stationary one.

    `policy`:

    * `"racing"` -- spend `r0_frac` of the restarts cycling the arms, then give
      every remaining restart to the arm with the best observed S'. One
      hyperparameter. It answers the question the method exists to ask -- can
      per-instance selection recover the guidance benefit without paying its cost
      on the families where it hurts? -- and nothing more.
    * `"ucb1"` -- after one pull each, take `argmax(mean_a + c * sqrt(2 ln t /
      n_a))`. Also one hyperparameter. Worth the extra machinery only if racing
      already works and the remaining question is budget efficiency.

    `budget`, when given, is asserted to equal `runs * iterations`. Pass it from
    the plain arm's adopted configuration and the equal-total-budget comparison
    becomes a property of the code rather than of the experimental protocol.

    `centrality_type` must name a single measure or be `"mixture"`. `"all"` --
    which `guided_tabu` accepts, cycling the four measures across restarts -- is
    refused: a second thing varying per pull would confound every arm's reward
    with which matrix it happened to draw, and with a realistic `runs` there are
    not enough pulls to average that out.

    `arm_log`, if a list, receives one `(pull, arm_name, s_prime)` per restart.
    That log is the direct evidence for the instance-dependence claim -- it should
    show `plain` winning on BA and ER and a guided arm winning on the modular
    mirror, without the method ever being told which is which.

    Returns `(best_state, best_sprime)`, the same contract as
    `tabu.robust_tabu` and `tabu_centrality.guided_tabu`.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}, expected one of {POLICIES}")
    if centrality_type == "all":
        raise ValueError(
            "hybrid_tabu needs one similarity matrix; 'all' varies the matrix "
            "per restart, which is a second per-pull axis the bandit cannot "
            "separate from the arm. Name a measure or pass 'mixture'."
        )
    check_budget(budget, runs, iterations)

    A = np.asarray(A, dtype=float)
    M = (mixture_similarity(A, weights, beta) if centrality_type == "mixture"
         else similarity_matrix(A, centrality_type, beta))
    built = build_arms(arms, M)
    k = len(built)
    if k == 0:
        raise ValueError("hybrid_tabu needs at least one arm")

    common = dict(iterations=iterations, tenure_lo=tenure_lo,
                  tenure_hi=tenure_hi, fp=fp, patience=patience)

    totals = {"iterations_used": 0, "iterations_offered": 0}
    tracker = {"best": None, "key": None}

    def pull(t, a):
        """One restart under arm `a`; the schedule is `run_bandit`'s business."""
        name, arm_kwargs = built[a]
        arm_stats = {}
        state, s_prime = robust_tabu(
            A, runs=1, seed=None if seed is None else seed + t,
            stats=arm_stats, **arm_kwargs, **common)
        for key in totals:
            totals[key] += arm_stats.get(key, 0)

        if arm_log is not None:
            arm_log.append((t, name, float(s_prime)))

        # Same cross-restart ordering as `guided_tabu`: a collapsed restart's
        # spuriously low S' must not win here after `robust_tabu` correctly
        # ranked it below a clean one there.
        fps = sum(1 for u, v in enumerate(state) if u == v)
        rk = restart_key(s_prime, fps, A.shape[0])
        if tracker["key"] is None or rk < tracker["key"]:
            tracker["best"], tracker["key"] = (state, s_prime), rk
        return s_prime

    outcome = run_bandit(k, runs, pull, policy=policy, r0_frac=r0_frac,
                         ucb_c=ucb_c)

    if stats is not None:
        stats.update(totals)
        stats["arm_pulls"] = {built[i][0]: outcome["pulls"][i] for i in range(k)}
        stats["arm_best"] = {built[i][0]: outcome["best_s"][i] for i in range(k)}
        stats["selected_arm"] = built[outcome["selected"]][0]
        # Recorded rather than left to the caller: `runs` is the requested pull
        # count and the schedule may stop short of it, so the two are not
        # interchangeable when reading a log back.
        stats["restarts"] = int(sum(outcome["pulls"]))
    return tracker["best"]
