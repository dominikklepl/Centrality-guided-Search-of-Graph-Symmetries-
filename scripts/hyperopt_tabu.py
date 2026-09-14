#!/usr/bin/env python3
"""Optuna search for the tabu-search arms.

One script, two arms, switched by `SYM_TABU_VARIANT`:

    SYM_TABU_VARIANT=tabu   (default)  plain TS      -> hyperparameters/tabu_hyperopt*/
    SYM_TABU_VARIANT=sgts              guided SGTS   -> hyperparameters/tabu_centrality_hyperopt*/

Batching, pruning, weighting, storage and the `--metric` choice between S and S'
come from `hyperopt_common`. The iteration budget is a fixed constant, identical
in both arms; see `ITERATIONS`.
"""

import os
import sys

import optuna

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.tabu.hybrid import POLICIES, hybrid_tabu  # noqa: E402
from src.tabu.tabu import robust_tabu  # noqa: E402
from src.tabu.tabu_centrality import CENTRALITIES, guided_tabu  # noqa: E402

import hyperopt_common as hc  # noqa: E402
from hyperopt_population import guidance_space  # noqa: E402

# Pin how the guidance acts, instead of searching it: a searched categorical
# splits the trial budget across three disjoint sub-spaces whose branches share
# no parameters. `both` is the default and the only mode that keeps
# `candidate_fraction` and `bias_strength` both live; the pure modes are its
# boundary cases (fraction -> 1 is `bias`, strength -> 0 is `mask`).
GUIDANCE_MODE = (os.environ.get("SYM_TABU_GUIDANCE_MODE", "").lower()
                 or "both")
if GUIDANCE_MODE not in (None, "mask", "bias", "both"):
    raise SystemExit(
        f"SYM_TABU_GUIDANCE_MODE must be mask|bias|both, got {GUIDANCE_MODE!r}")

VARIANT = os.environ.get("SYM_TABU_VARIANT", "tabu").lower()
if VARIANT not in ("tabu", "sgts", "hybrid"):
    raise SystemExit(
        f"SYM_TABU_VARIANT must be 'tabu', 'sgts' or 'hybrid', got {VARIANT!r}")
METHOD = {"tabu": "tabu", "sgts": "tabu_centrality",
          "hybrid": "tabu_hybrid"}[VARIANT]

# Cap on tr(P). `None` -- the default -- means `max_fixed_points(n)`, the same
# 0.25n every method is judged against, derived per graph because it depends on
# n. An integer in SYM_TABU_MAX_FP overrides it for one-off probes. TS is the
# only arm that produces solutions above 0.25n, and under an n/2 trial
# constraint it produced no feasible trial at all across a whole search, because
# the collapse was in the space it was searching rather than in a corner of it.
# Capping the search at 0.25n makes search and evaluation agree by construction
# and leaves the trial constraint as a backstop that should never fire.
_MAX_FP_ENV = os.environ.get("SYM_TABU_MAX_FP", "").strip()
MAX_FIXED_POINTS = int(_MAX_FP_ENV) if _MAX_FP_ENV else None

# Independent random starts inside one search call, fixed rather than tuned so
# the per-run budget matches SA. Not the 5 recorded runs per test graph.
RUNS = 4

#: The total iteration budget one search call may spend on one graph, equal
#: across the three arms. Plain TS and SGTS spend it as `RUNS` restarts of
#: `ITERATIONS`; the hybrid searches how to *split* it, never how much there is.
def budget():
    return RUNS * ITERATIONS

# Iteration budget: fixed, identical in both arms, neither tuned nor cut short
# by a stagnation stop.
#
# Not tuned, because the budget decides how much compute the method gets rather
# than how it behaves: searches allowed to tune it picked 4112 iterations for TS
# against 6915 for SGTS, and that difference alone accounts for about half the
# arms' S' gap.
#
# No stagnation stop, unlike SA, BASIN, PSO and DE, because tabu has not
# converged when patience fires: in the patience sweep `cap_bound` is 0 in all
# 360 rows, `iterations_used` grows in proportion to patience at every rung, and
# at n=100 the largest setting tried (25600, spending 273663 iterations) still
# has S' falling, 0.1167 -> 0.0936.
#
# 30000 sits between the sweep's rungs of 23406 iterations (S' 0.1220 at n=100)
# and 44474 (S' 0.1021), at roughly 6 s per run at n=100. It is above the
# collapse onset of ~7758 iterations per run at n=100, deliberately: the
# degeneracy is policed by the feasibility constraint on the sampler, not by
# starving the method of iterations.
_PIN_ENV = os.environ.get("SYM_TABU_ITERATIONS", "").strip()
ITERATIONS = int(_PIN_ENV) if _PIN_ENV else 30000

# Ceiling on the guidance bias, in standard deviations of the candidate S'. The
# bias sweep puts every value above ~0.05 firmly inside the collapse: mean S'
# falls from 0.0948 at bias 0 to 0.0677 at bias 1.0 while max F rises from 50 to
# 98 = n-2, so the apparent gain is the degeneracy. 1.0 keeps room past the
# sweep's optimum without handing TPE a band it can only be punished for
# entering.
BIAS_MAX = float(os.environ.get("SYM_TABU_BIAS_MAX", 1.0))

# Feasibility treatment, overwritten from the CLI in __main__. Module level so
# objective() can read it.
FEASIBILITY = "constraint"

_PATIENCE_ENV = os.environ.get("SYM_TABU_PATIENCE", "").strip()
PATIENCE = int(_PATIENCE_ENV) if _PATIENCE_ENV else None

METRIC = "sprime"
DATA_DIR = "data/training/"
N_TRIALS = 500
SEED = 42
BATCHES = []
GRAPH_WORKERS = 1
WEIGHTING = "graph"

get_all_files = hc.get_all_files


def evaluate_graph(A, params, metric):
    """One graph, one configuration. Pure: every input is an argument."""
    common = dict(
        iterations=int(params["iterations"]),
        tenure_lo=params["tenure_lo_ratio"],
        tenure_hi=params["tenure_lo_ratio"] + params["tenure_span"],
        runs=int(params.get("runs", RUNS)),
        seed=params["seed"],
        fp=MAX_FIXED_POINTS if MAX_FIXED_POINTS is not None
        else hc.max_fixed_points(A.shape[0]),
        patience=params.get("patience"),
    )
    if "policy" in params:
        # Checked before `candidate_fraction`, which the hybrid also carries.
        best_state, _ = hybrid_tabu(
            A,
            centrality_type=params["centrality_type"],
            beta=params["beta"],
            weights=params.get("weights"),
            arms=params["arms"],
            policy=params["policy"],
            r0_frac=params.get("r0_frac", 0.5),
            ucb_c=params.get("ucb_c", 1.0),
            budget=budget(),
            **common,
        )
    elif "candidate_fraction" in params:
        best_state, _ = guided_tabu(
            A,
            centrality_type=params["centrality_type"],
            beta=params["beta"],
            candidate_fraction=params["candidate_fraction"],
            guidance_mode=params.get("guidance_mode", "mask"),
            bias_strength=params.get("bias_strength", 0.0),
            weights=params.get("weights"),
            **common,
        )
    else:
        best_state, _ = robust_tabu(A, **common)

    # `(value, collapse violation)`. The value is the honest metric even when
    # the solution collapsed; excluding the collapse is the constraint's job.
    return hc.score_and_violation_from_perm(A, best_state, metric=metric)


def suggest(trial):
    """The search space. The budget is not in it -- see ITERATIONS."""
    params = {
        # Not a suggestion: absent from the space, not given collapsed bounds.
        "iterations": ITERATIONS,
        # Taillard's tenure is uniform on [0.9n, 1.1n]; both ends are searched
        # here as multiples of n, parameterised as a floor plus a span so the
        # range can never invert.
        "tenure_lo_ratio": trial.suggest_float("tenure_lo_ratio", 0.3, 1.5),
        "tenure_span": trial.suggest_float("tenure_span", 0.0, 0.6),
        # Fixed per trial so a configuration is scored on one search, not on the
        # luck of a different stream per graph.
        "seed": SEED,
        "patience": PATIENCE,
    }
    return _guidance_params(trial, params)


def _guidance_params(trial, params):
    """Add the guidance parameters of the arm being searched, if any."""
    if VARIANT == "sgts":
        # The blend mode, its conditional weights and `beta` -- tabu's name for
        # the division constant the other arms call
        # `centrality_division_constant`. No `centrality_weight`: tabu's
        # guidance strength is `candidate_fraction` and `bias_strength` below.
        params.update(
            guidance_space(
                trial, dc_key="beta", with_weight=False, dc_bounds=(1e-3, 1.0)
            )
        )
        # How the guidance acts. A candidate-list restriction can only remove
        # moves from view, duplicating what the tabu memory already does; the
        # bias mode reorders the moves that were scanned, which it does not.
        params["guidance_mode"] = GUIDANCE_MODE or trial.suggest_categorical(
            "guidance_mode", ["mask", "bias", "both"])
        if params["guidance_mode"] in ("mask", "both"):
            params["candidate_fraction"] = trial.suggest_float(
                "candidate_fraction", 0.05, 1.0)
        else:
            # Scanned in full; recorded so best_params.pkl is self-describing.
            params["candidate_fraction"] = 1.0
        if params["guidance_mode"] in ("bias", "both"):
            # In standard deviations of the candidate S' within an iteration,
            # so the same value means the same thing at every n. Useful range
            # measured around 0.1-0.5 and flat above it. Log scale, floored at
            # 0.01, which is already indistinguishable from no guidance.
            params["bias_strength"] = trial.suggest_float(
                "bias_strength", 0.01, BIAS_MAX, log=True)
        else:
            params["bias_strength"] = 0.0
    elif VARIANT == "hybrid":
        params.update(_hybrid_params(trial))
    return params


#: How the shared budget may be split. Four arms make `runs=4` one pull each
#: and no pull left to exploit with, so 8 is the floor; every value divides
#: `budget()` exactly.
HYBRID_RUNS = (8, 10, 12, 16, 20, 24)


def _hybrid_params(trial):
    """The hybrid's own space: how to split the budget, and what to choose among.

    Three groups: the budget split (`runs`), the arm definitions (two bias
    strengths and a mask fraction), and the one policy hyperparameter.
    `iterations` is derived, never suggested.

    `centrality_type` is pinned to `"mixture"` because `hybrid_tabu` refuses
    `"all"`, which cycles the four measures across restarts: a matrix that
    changes per pull is a second per-pull axis the selector cannot separate from
    the arm. A mixture at a simplex vertex is single-centrality guidance.
    """
    runs = trial.suggest_categorical("runs", list(HYBRID_RUNS))
    b = budget()
    if b % runs:
        raise SystemExit(
            f"budget {b} is not divisible by runs={runs}; adjust HYBRID_RUNS or "
            "the iteration budget rather than letting a trial run short")

    # Ordered by construction, so the two bias arms are never swapped.
    bias_lo = trial.suggest_float("bias_lo", 0.01, 0.3, log=True)
    bias_hi = bias_lo * trial.suggest_float("bias_ratio", 2.0, 100.0, log=True)
    mask_fraction = trial.suggest_float("mask_fraction", 0.05, 0.5)

    policy = trial.suggest_categorical("policy", ["racing", "ucb1"])
    params = {
        "runs": runs,
        "iterations": b // runs,
        "policy": policy,
        "arms": (
            ("plain", None, 1.0, 0.0),
            ("bias_lo", "bias", 1.0, bias_lo),
            ("bias_hi", "bias", 1.0, min(bias_hi, BIAS_MAX)),
            ("mask", "mask", mask_fraction, 0.0),
        ),
        "beta": trial.suggest_float("beta", 1e-3, 1.0, log=True),
        "centrality_type": "mixture",
        "weights": {c: trial.suggest_float(f"w_{c}", 0.0, 1.0)
                    for c in CENTRALITIES},
    }
    if policy == "racing":
        params["r0_frac"] = trial.suggest_float("r0_frac", 0.2, 0.8)
    else:
        params["ucb_c"] = trial.suggest_float("ucb_c", 0.1, 2.0, log=True)
    return params


def objective(trial):
    params = suggest(trial)
    # `centrality_type` is pinned and `weights` is assembled from four separate
    # suggestions, so neither appears in `study.best_params`, which is what
    # `save_best` pickles without this attribute.
    trial.set_user_attr("resolved_params", params)

    res, seen = [], []
    for step, batch in enumerate(BATCHES, start=1):
        tasks = [(A, params, METRIC) for A in batch]
        res.extend(hc.map_graphs(evaluate_graph, tasks, GRAPH_WORKERS))
        seen.extend(batch)

        value, constraint, cstats = hc.fold_results(res, seen, WEIGHTING, FEASIBILITY)
        # Recorded every batch so a pruned trial still reports collapse.
        hc.record_constraint(trial, constraint, cstats)

        if step < len(BATCHES):
            trial.report(value, step)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return value


if __name__ == "__main__":
    cfg = hc.parse_args(METHOD, default_trials=N_TRIALS, default_seed=SEED)
    METRIC = cfg.metric
    WEIGHTING = cfg.weighting
    FEASIBILITY = cfg.feasibility
    DATA_DIR = cfg.data_dir
    SEED = cfg.seed

    print(f"==== {cfg.method} hyperparameter search ====")
    print(f"  variant   : {VARIANT}")
    print(f"  objective : {cfg.metric}")
    print(f"  weighting : {cfg.weighting}")
    print(f"  collapse  : {cfg.feasibility}")
    if VARIANT == "hybrid":
        print(f"  budget    : {budget()} = {RUNS} x {ITERATIONS}, split over "
              f"runs in {list(HYBRID_RUNS)}")
        print(f"  arms      : plain, bias_lo, bias_hi, mask; "
              f"bias <= {BIAS_MAX}; policies {list(POLICIES)}")
        print(f"  patience  : {PATIENCE or 'off'}")
    else:
        print(f"  iterations: {ITERATIONS} fixed, patience {PATIENCE or 'off'}")
        if VARIANT != "tabu":
            print(f"  guidance  : mode {GUIDANCE_MODE or 'tuned'}, "
                  f"bias <= {BIAS_MAX}")
    print(f"  trials    : {cfg.trials}")
    print(f"  storage   : {cfg.storage or 'in-memory'}")
    print(f"  output    : {cfg.output_dir}")

    BATCHES = hc.load_graph_batches(dir=cfg.data_dir, n_batches=cfg.prune_batches)
    GRAPH_WORKERS = cfg.graph_workers
    print(f"  graphs    : {sum(len(b) for b in BATCHES)} in "
          f"{len(BATCHES)} batches of {[len(b) for b in BATCHES]}")
    print(f"  workers   : {GRAPH_WORKERS} per batch ({hc.start_method()} start)")
    print(f"  pruner    : {cfg.pruner}")

    study = hc.build_study(cfg)

    # cfg.trials is a total, not an increment: this search may be a
    # continuation resubmission into an existing journal. See
    # hyperopt_common.remaining_trials.
    todo = hc.remaining_trials(cfg, study)
    print(f"  trials    : {todo} remaining of {cfg.trials} target")

    study.optimize(
        objective,
        n_trials=todo,
        n_jobs=cfg.n_jobs,
        show_progress_bar=cfg.n_jobs == 1,
    )

    hc.save_best(cfg, study,
                 notes=f"Tabu search, variant {VARIANT}. Run with `--metric sprime` "
                       f"to tune against the fixed-point-normalised score.")
    print("Optimization complete!")
