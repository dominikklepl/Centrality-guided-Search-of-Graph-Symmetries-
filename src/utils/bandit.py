"""The arm-selection policy shared by every guided-bandit arm.

One pull is one restart. Restarts begin from a fresh random initialisation, so an
arm's rewards are independent draws from a fixed distribution: the bandit problem
is stationary, no discounting or sliding window is needed, and the textbook UCB1
bound applies as stated. This is why the pull is a whole restart rather than a
segment of one -- segmenting would let arms inherit each other's progress and
quietly turn a stationary problem into a non-stationary one.

The policy lives here, once, because four methods now use it (TS, SA, QSA,
BASIN). What differs between them is only what an *arm* is -- a guidance mask, a
proposal flatness, a weight on a linear term -- and how a pull is executed. The
selector must not differ, or "the same bandit, four methods" becomes four
selectors that happen to share a name, and any difference between the methods'
adaptivity would be uninterpretable.

Two things a guided-bandit arm must not become, both guarded outside this module
because both are budget questions:

* **Best-of-k-runs in disguise.** Running four configurations and keeping the
  best is trivially better than running one, given four times the budget. Every
  comparison is at equal *total* budget -- restarts times per-restart iterations
  -- never equal restarts, and each `hybrid_*` takes a `budget` argument it
  asserts against, so the claim is a property of the code rather than of the
  caption. `check_budget` below is that assertion.
* **A tuned selector.** Each policy has exactly one hyperparameter. Anything
  more and the adaptivity would be doing less work than the tuning of the
  adaptivity.
"""

import math

import numpy as np

#: The two allocation policies. `racing` answers the question the method exists
#: to ask -- can per-instance selection recover the guidance benefit without
#: paying its cost where guidance hurts? -- with one hyperparameter (`r0_frac`).
#: `ucb1` is worth its extra machinery only if racing already works and the
#: remaining question is budget efficiency; it also has one (`ucb_c`).
POLICIES = ("racing", "ucb1")


def check_budget(budget, runs, per_run, unit="iterations"):
    """Raise unless `runs * per_run == budget`; a no-op when `budget` is None.

    The equal-total-budget comparison is the whole defence of an adaptive arm, so
    it is enforced where it can fail rather than asserted in prose. Callers pass
    the plain arm's adopted product.
    """
    if budget is None:
        return
    if runs * per_run != budget:
        raise ValueError(
            f"budget {budget} != runs * {unit} = {runs} * {per_run} = "
            f"{runs * per_run}. An adaptive arm is only meaningful against a "
            f"plain arm given the same total {unit}."
        )


def normalise_reward(s, s_lo, s_hi):
    """Map an S' to a reward in [0, 1], larger being better.

    UCB1's guarantees are stated for bounded rewards, and S' is neither bounded
    nor on a comparable scale between instances -- a BA n=100 d=0.40 graph sits
    near 0.25 where a modular mirror sits near 0.006. The scale is therefore
    taken from the warm-up round on *this* instance, which is also the only place
    it could come from without a held-out set. A degenerate round (every arm
    identical, or a single warm-up pull) gets 0.5, i.e. no information.
    """
    if not (s_hi > s_lo):
        return 0.5
    return float(np.clip((s_hi - s) / (s_hi - s_lo), 0.0, 1.0))


def explore_count(policy, runs, k, r0_frac):
    """How many restarts are spent comparing before any are spent exploiting.

    At least one per arm under either policy -- an arm never pulled has no
    observation, and both policies would otherwise be choosing among unknowns.
    Racing spends `r0_frac` of the budget; UCB1 spends the minimum, because its
    exploration continues inside the exploiting phase by construction.
    """
    if policy == "racing":
        return min(runs, max(k, int(round(r0_frac * runs))))
    return min(runs, k)


def run_bandit(k, runs, pull, policy="racing", r0_frac=0.5, ucb_c=1.0,
               should_stop=None):
    """Allocate `runs` pulls over `k` arms, calling `pull(t, arm) -> s_prime`.

    `pull` executes one restart of the underlying method under arm `arm` and
    returns its S'. Everything the caller wants to keep -- the permutation, the
    per-restart statistics, the cross-restart best under `restart_key` -- it keeps
    inside its own closure; this function owns the *schedule* and nothing else.

    Returns a dict with `pulls`, `best_s` (best S' observed per arm), `reward_sum`,
    `explore` and `selected` (the index of the leading arm at the end).

    Selection during the exploiting phase is by *best observed* S', not by mean:
    the run returns its single best restart, so an arm that produced one excellent
    and one poor result is worth more than one that was consistently mediocre.
    Ties go to the lowest index, so callers should list the plain arm first -- the
    conservative default when the guidance has shown nothing.

    `should_stop(t)`, if given, is checked before every pull and ends the schedule
    early when it returns true. It exists for methods whose per-restart spend is
    data-dependent -- annealing stops on stagnation, so `runs * steps` bounds the
    total only nominally -- and lets the caller enforce the equal-budget claim on
    *steps actually spent*. Left `None`, the schedule is exactly `runs` pulls.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}, expected one of {POLICIES}")
    if k < 1:
        raise ValueError("a bandit needs at least one arm")

    explore = explore_count(policy, runs, k, r0_frac)

    pulls = [0] * k
    reward_sum = [0.0] * k
    best_s = [math.inf] * k
    warmup_scores = []

    for t in range(runs):
        if should_stop is not None and should_stop(t):
            break

        if t == explore and warmup_scores:
            # The warm-up rewards can only be scored once the round is over --
            # the scale they are normalised against is the round's own spread.
            # They have to be credited *here*, before the first exploiting
            # selection, or UCB1 would choose among arms whose means are all zero
            # and degenerate into round-robin.
            lo, hi = min(warmup_scores), max(warmup_scores)
            for j, s in enumerate(warmup_scores):
                reward_sum[j % k] += normalise_reward(s, lo, hi)

        if t < explore:
            a = t % k
        elif policy == "racing":
            a = int(np.argmin(best_s))
        else:
            ucb = [reward_sum[i] / pulls[i]
                   + ucb_c * math.sqrt(2.0 * math.log(t + 1) / pulls[i])
                   if pulls[i] else math.inf
                   for i in range(k)]
            a = int(np.argmax(ucb))

        s_prime = pull(t, a)

        pulls[a] += 1
        best_s[a] = min(best_s[a], s_prime)
        if t < explore:
            warmup_scores.append(s_prime)
        else:
            reward_sum[a] += normalise_reward(s_prime, min(warmup_scores),
                                              max(warmup_scores))

    return {
        "pulls": pulls,
        "best_s": best_s,
        "reward_sum": reward_sum,
        "explore": explore,
        "selected": int(np.argmin(best_s)),
    }
