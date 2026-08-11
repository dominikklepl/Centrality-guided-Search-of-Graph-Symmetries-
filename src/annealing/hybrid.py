"""SGSA-A -- simulated annealing that picks its own guidance, per instance.

The guided-bandit arm of the annealing family, and the exact analogue of
`src/tabu/hybrid.py`. The argument for it is the same measurement: centrality
guidance helps on some graph families and hurts on others, so any single tuned
guidance strength is a composition-weighted compromise over whatever happens to
be in `data/training/` -- a statement about the training set rather than about
centrality. Here the guidance is chosen per instance from observed S', which is
free to observe because every restart ends with one.

What an arm *is* differs from the tabu case, because the two methods inject
guidance in different places. SGTS reranks or masks the swap scan; SGSA biases
the **proposal distribution** -- `move` picks the first node uniformly and the
second from a distribution built out of the similarity matrix, floored at
`probability_constant`. So this family has two knobs and they are not
interchangeable:

* `probability_constant` -- the *floor*. Larger is flatter, i.e. weaker
  guidance; at a large enough value the proposal is uniform and the arm is the
  plain annealer in all but name.
* `division_constant` -- the *peakedness* of the similarity matrix itself. It
  changes which nodes count as similar rather than how strongly similarity is
  followed, so it is a second mechanism in the sense the tabu arm's `mask` is,
  and the default arm set spans both.

The plain arm is literally `src/annealing/sa.py`'s annealer, not a guided one
with the guidance turned down: "guidance does not help here" is the correct
answer on BA and ER, and the selector can only reach it if it is reachable.

One deliberate difference from `sa_eigenvector_two_step.annealing`: restarts are
compared here with `restart_key`, as the plain annealer and every other family
do, rather than on raw S'. Ranking restarts by S' alone lets a collapsed restart
with a spuriously low score win, which is exactly what the shared ordering
exists to prevent. That published SGSA selects on raw S' is a defect of that
function; it is left alone there, because changing it would silently move the
V1 SGSA numbers.
"""

import random

import numpy as np

from .sa import SymmetryAproximator as PlainAnnealer
from .sa import check, count_fp
from .sa_eigenvector_two_step import SymmetryAproximator as GuidedAnnealer
from .sa_eigenvector_two_step import similarity_matrix
from ..utils.bandit import POLICIES, check_budget, run_bandit  # noqa: F401
from ..utils.objective import guidance_matrices, restart_key

#: The default arm set, as `(name, mode, division_scale, probability_constant)`.
#: `mode` is `None` for the plain annealer. `division_scale` multiplies the
#: caller's `division_constant`, so the arms differ in matrix peakedness without
#: the arm set having to know what scale the tuned matrix is on.
#:
#: `guide_hi` at 0.01 is the published SGSA default and `guide_lo` at 0.1 is a
#: markedly flatter proposal; `peaked` holds the strength fixed and sharpens the
#: matrix instead, which is the second mechanism.
DEFAULT_ARMS = (
    ("plain", None, 1.0, 0.0),
    ("guide_lo", "guided", 1.0, 0.1),
    ("guide_hi", "guided", 1.0, 0.01),
    ("peaked", "guided", 0.1, 0.01),
)


def build_arms(specs, A, centrality_type, division_constant, weights):
    """Resolve arm specifications to `(name, mode, similarity matrix, pc, dc)`.

    Each distinct `division_scale` costs one matrix build, cached, because the
    centrality itself does not depend on the scale but the matrix does. The
    plain arm carries no matrix at all.

    Every arm shares the caller's `temp`. Racing over the temperature would be
    per-instance hyperparameter search rather than per-instance guidance
    selection, which is a different claim -- the whole arm set is tuned jointly,
    once, against the training corpus, and only the guidance is chosen per
    instance.
    """
    cache = {}
    out = []
    for name, mode, scale, pc in specs:
        if mode not in (None, "guided"):
            raise ValueError(f"unknown mode {mode!r} for arm {name!r}")
        if mode is None:
            out.append((name, None, None, 0.0, division_constant))
            continue
        dc = division_constant * scale
        if dc not in cache:
            # One matrix, built with annealing's own convention (the diagonal
            # differs from the house one and `move` reads it) and returned at
            # unit mean, so `probability_constant` means the same thing across
            # arms and across blends.
            cache[dc] = guidance_matrices(
                np.asarray(A, dtype=float), centrality_type, 1, weights, dc,
                builder=similarity_matrix,
            )[0]
        out.append((name, mode, cache[dc], pc, dc))
    return out


def hybrid_annealing(A, b=None, temp=1, steps=30000, runs=8, fp=None,
                     division_constant=1.0, centrality_type="eigenvector",
                     weights=None, patience=None, stats=None,
                     arms=DEFAULT_ARMS, policy="racing", r0_frac=0.5, ucb_c=1.0,
                     budget=None, step_budget=None, seed=None, arm_log=None):
    """Annealing that selects its guidance from observed S'.

    One pull is one restart, from a fresh fixed-point-free random permutation, so
    the rewards are stationary; see `src.utils.bandit`.

    `budget`, when given, is asserted to equal `runs * steps`. Pass the plain
    arm's adopted product and the equal-total-budget comparison becomes a
    property of the code rather than of the experimental protocol.

    That assertion is *nominal*, and for annealing alone that is not enough:
    with a stagnation stop, `steps` is a cap the run rarely reaches, so `runs *
    steps` bounds nothing and more restarts would simply be more compute.
    `step_budget` is therefore the hard version -- a ceiling on the steps
    actually spent across all pulls. Each pull is truncated to what remains and
    the schedule ends when nothing does, so the arm can never outspend the plain
    annealer no matter how the stop behaves. Pass it whenever `patience` is set;
    with `patience=None` every restart spends `steps` exactly and the two
    statements coincide.

    `centrality_type` must name a single measure or be `"mixture"`. `"all"`,
    which `sa_eigenvector_two_step.annealing` accepts by cycling the four
    measures across restarts, is refused: a second thing varying per pull would
    confound every arm's reward with which matrix it happened to draw.

    `arm_log`, if a list, receives one `(pull, arm_name, s_prime)` per restart --
    the direct evidence for the instance-dependence claim.

    Returns `(best_state, best_sprime)`, the contract of both `annealing`
    functions.
    """
    if centrality_type == "all":
        raise ValueError(
            "hybrid_annealing needs one similarity matrix; 'all' varies the "
            "matrix per restart, which is a second per-pull axis the bandit "
            "cannot separate from the arm. Name a measure or pass 'mixture'."
        )
    check_budget(budget, runs, steps, unit="steps")

    A = np.asarray(A, dtype=float)
    N = A.shape[0]
    mfp = N - 2 if fp is None else fp
    built = build_arms(arms, A, centrality_type, division_constant, weights)
    k = len(built)

    totals = {"steps_used": 0, "steps_offered": runs * steps}
    tracker = {"best": None, "key": None}

    def remaining():
        return (None if step_budget is None
                else int(step_budget) - totals["steps_used"])

    def pull(t, a):
        name, mode, M, pc, dc = built[a]
        left = remaining()
        run_steps = steps if left is None else min(steps, left)
        if seed is not None:
            # The annealer draws from both generators -- `random` for the
            # acceptance test and the plain `move`, `np.random` for the initial
            # permutation and the guided proposal -- so both are seeded, per
            # pull, from the caller's seed.
            random.seed(seed + t)
            np.random.seed(seed + t)

        perm = np.random.permutation(N)
        while check(perm):
            perm = np.random.permutation(N)

        if mode is None:
            SA = PlainAnnealer(list(perm), A, b, mfp)
        else:
            SA = GuidedAnnealer(
                list(perm), A, b, mfp,
                # The arm's own scale, so the recorded constant matches the
                # matrix that was actually built (the matrix wins either way --
                # `division_constant` is only read when none is passed).
                division_constant=dc,
                probability_constant=pc,
                similarity_matrix=M,
            )
        SA.Tmax = temp
        # Tmin only guards the cooling schedule; scaled with Tmax for the reason
        # given in both `annealing` functions.
        SA.Tmin = 0.01 * temp
        SA.steps = run_steps
        SA.patience = patience
        SA.copy_strategy = "slice"
        state, _ = SA.anneal()
        totals["steps_used"] += SA.steps_used

        fps = count_fp(state)
        s_prime = 4 * SA.energy() / (N * (N - 1) - fps * (fps - 1))

        if arm_log is not None:
            arm_log.append((t, name, float(s_prime)))

        rk = restart_key(s_prime, fps, N)
        if tracker["key"] is None or rk < tracker["key"]:
            tracker["best"], tracker["key"] = (state, s_prime), rk
        return s_prime

    outcome = run_bandit(
        k, runs, pull, policy=policy, r0_frac=r0_frac, ucb_c=ucb_c,
        # Stops the schedule short rather than running a zero-step restart, so
        # the arm never reports a pull it did not pay for.
        should_stop=None if step_budget is None else (lambda t: remaining() <= 0),
    )

    if stats is not None:
        stats.update(totals)
        stats["step_budget"] = step_budget
        stats["restarts"] = sum(outcome["pulls"])
        stats["arm_pulls"] = {built[i][0]: outcome["pulls"][i] for i in range(k)}
        stats["arm_best"] = {built[i][0]: outcome["best_s"][i] for i in range(k)}
        stats["selected_arm"] = built[outcome["selected"]][0]
    if tracker["best"] is None:
        raise ValueError(
            f"no restart ran: step_budget={step_budget} left nothing to spend")
    return tracker["best"]
