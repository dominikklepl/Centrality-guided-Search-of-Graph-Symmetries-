#!/usr/bin/env python3
"""Optuna search for the tabu-search arms.

One script, two arms, switched by `SYM_TABU_VARIANT`:

    SYM_TABU_VARIANT=tabu   (default)  plain TS      -> hyperparameters/tabu_hyperopt*/
    SYM_TABU_VARIANT=sgts              guided SGTS   -> hyperparameters/tabu_centrality_hyperopt*/

exactly the way `pbs/hyperopt_ga.pbs` switches the GA arms. Everything else --
batching, pruning, weighting, storage, the `--metric` choice between S and S' --
comes from `hyperopt_common`, so this search enumerates the training graphs in
the same order as the other four.

The iteration budget is a fixed constant here, identical in both arms; see
`ITERATIONS` below for why tabu neither tunes it nor stops on stagnation.
"""

import os
import sys

import optuna

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.tabu.tabu import robust_tabu  # noqa: E402
from src.tabu.tabu_centrality import guided_tabu  # noqa: E402

import hyperopt_common as hc  # noqa: E402
# Imported rather than re-declared so every guided arm searches identical
# guidance bounds; a second copy of these lines is how two arms drift.
from hyperopt_population import guidance_space  # noqa: E402

# Pin how the guidance acts, instead of searching it. Searching the categorical
# splits the trial budget across three disjoint sub-spaces and is what the first
# SGTS search did: 179 trials went to `bias`, 29 to `mask` and 2 to `both`, so
# a fifth of the budget was spent on modes the mechanism already rules out and
# TPE had to model a categorical whose branches share no parameters.
#
# `both` is the adopted default (decision: Dominik, 2026-08-01). It is the only
# mode that keeps `candidate_fraction` and `bias_strength` both live, so the
# tuner chooses how much of each channel to use rather than being told; the
# pure modes are its boundary cases (fraction -> 1 is `bias`, strength -> 0 is
# `mask`), which means this space strictly contains them rather than competing
# with them.
GUIDANCE_MODE = (os.environ.get("SYM_TABU_GUIDANCE_MODE", "").lower()
                 or "both")
if GUIDANCE_MODE not in (None, "mask", "bias", "both"):
    raise SystemExit(
        f"SYM_TABU_GUIDANCE_MODE must be mask|bias|both, got {GUIDANCE_MODE!r}")

VARIANT = os.environ.get("SYM_TABU_VARIANT", "tabu").lower()
if VARIANT not in ("tabu", "sgts"):
    # `sgts_mix` is retired: the blend mode is a searched conditional parameter
    # now, so "best-of-four" and "weighted mixture" are two corners of one space
    # rather than two studies competing for the same trial budget.
    raise SystemExit(
        f"SYM_TABU_VARIANT must be 'tabu' or 'sgts', got {VARIANT!r}")
METHOD = "tabu" if VARIANT == "tabu" else "tabu_centrality"

# Cap on tr(P). `None` -- the default -- now means `max_fixed_points(n)`, the
# same 0.25n every method is judged against, derived per graph rather than
# fixed here because it depends on n. An integer in SYM_TABU_MAX_FP still
# overrides it for one-off probes.
#
# This was 0 -- fixed points banned outright during the search -- because taboo
# search tuned without the ban reaches mean F = 14.8 at n <= 100 on the test set
# (2026-07-31) while every other method sits at 0.6-3.9, so part of its advantage
# came from a regime none of the others occupy. But banning them made the search
# and the evaluation disagree, and held TS to a constraint SA does not face, so
# the ablation was no longer measuring the same thing across methods. The
# decision (Dominik, 2026-08-01) is to give TS exactly SA's cap in both stages
# and to report mean F alongside S' so the reader can see the regime each method
# occupies. That is still the rule; what changed on 2026-08-04 is the cap
# itself. n-2 turned out to be no constraint at all on this method -- TS was the
# only arm producing solutions above 0.25n, and under the old n/2 trial
# constraint it produced no feasible trial at all across a whole search, because
# the collapse was in the space it was searching rather than in a corner of it.
# Capping the search at 0.25n makes the two stages agree by construction and
# leaves the trial constraint as a backstop that should never fire.
_MAX_FP_ENV = os.environ.get("SYM_TABU_MAX_FP", "").strip()
MAX_FIXED_POINTS = int(_MAX_FP_ENV) if _MAX_FP_ENV else None

# Independent random starts inside one search call, fixed rather than tuned so
# the per-run budget matches SA, which hard-codes runs=4 in both its arms
# (`run_annealing.py:83`, `scripts/hyperopt_sa.py:56`). Not to be confused with
# the 5 recorded runs per test graph that every method gets.
RUNS = 4

# Iteration budget: fixed, identical in both arms, and neither tuned nor cut
# short by a stagnation stop. Both of the alternatives were tried and both fail
# on this method specifically.
#
# *Not tuned*, because the budget is the one lever that moves tabu's answer
# qualitatively rather than quantitatively, so a tuner handed it does not
# choose a hyperparameter -- it chooses how much compute the method gets. The
# two searches that were allowed to do so picked 4112 iterations for TS against
# 6915 for SGTS, and the matched-budget rerun of 2026-08-01 showed that the
# 4112 -> 6915 difference alone accounts for about half the arms' S' gap
# (0.09243 -> 0.09092, against SGTS's 0.08932). An ablation whose guided arm
# also buys 68% more compute cannot attribute anything to guidance. Pinning the
# same value in both arms is the only version of this comparison that measures
# guidance, and it lets the two searches run concurrently rather than forcing
# SGTS to wait on TS's selection.
#
# *No stagnation stop*, unlike SA, BASIN, PSO and DE, because tabu has not
# converged when patience fires. `results/sweeps_20260801/tabu_patience_sweep*`
# is unambiguous on this: `cap_bound` is 0 in all 360 rows, `iterations_used`
# grows in proportion to patience at every rung, and at n=100 the largest
# setting tried (25600, spending 273663 iterations and 51 s per run) still has
# S' falling, 0.1167 -> 0.0936. There is no patience at which tabu is flat and
# affordable, so "a cap high enough never to bind" has no value to take here.
# The honest description is a fixed budget, reported as such.
#
# 30000 sits between the sweep's measured rungs of 23406 iterations (S' 0.1220
# at n=100) and 44474 (S' 0.1021), and costs roughly 6 s per run at n=100 --
# about 4 h for a 500-trial search on 32 cores. It is comfortably above the
# collapse onset of ~7758 iterations per run at n=100, which is deliberate: the
# degeneracy is now policed by the feasibility constraint on the sampler, not by
# starving the method of iterations until it cannot reach the near-identity. A
# budget chosen to hide the regime would make TS the one method whose feasible
# set is enforced by its stopping rule.
_PIN_ENV = os.environ.get("SYM_TABU_ITERATIONS", "").strip()
ITERATIONS = int(_PIN_ENV) if _PIN_ENV else 30000

# Ceiling on the guidance bias, in standard deviations of the candidate S'. The
# sweep of 2026-08-01 (`results/bias_sweep.csv`, `scripts/bias_sweep.py`) put
# every value above ~0.05 firmly inside the collapse: mean S' falls from 0.0948
# at bias 0 to 0.0677 at bias 1.0 while max F rises from 50 to 98 = n-2, so the
# apparent gain is the degeneracy rather than better symmetry. The old ceiling
# of 3.0 spent trials in a region that is now excluded by the constraint anyway;
# 1.0 keeps the interesting range with room past where the sweep found the
# optimum, without handing TPE a wide band it can only be punished for entering.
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
        runs=RUNS,
        seed=params["seed"],
        fp=MAX_FIXED_POINTS if MAX_FIXED_POINTS is not None
        else hc.max_fixed_points(A.shape[0]),
        patience=params.get("patience"),
    )
    if "candidate_fraction" in params:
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
    # the solution collapsed; keeping the collapse out of the search is the
    # constraint's job, not the score's. Evaluation applies neither.
    return hc.score_and_violation_from_perm(A, best_state, metric=metric)


def suggest(trial):
    """The search space. The budget is not in it -- see ITERATIONS."""
    params = {
        # Not a suggestion. The dimension is absent from the space rather than
        # given collapsed bounds, so TPE never models a constant.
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
        # the division constant every other arm calls
        # `centrality_division_constant`. Shared verbatim with SGSA, SGQSA,
        # SGPSO and SGDE, so no two guided arms can be handed different guidance
        # bounds. `beta` keeps its own 1e-3..1 ceiling, the range this working
        # arm was tuned over. No `centrality_weight`: tabu's guidance strength is
        # `candidate_fraction` and `bias_strength` below, and a third scale
        # factor would be a dimension that changes nothing.
        params.update(
            guidance_space(
                trial, dc_key="beta", with_weight=False, dc_bounds=(1e-3, 1.0)
            )
        )
        # How the guidance acts. The first search of this space offered only the
        # candidate-list restriction and converged to candidate_fraction=0.998,
        # i.e. it turned the guidance off, and the resulting arm tied plain TS on
        # 73% of the test graphs. A restriction can only remove moves from view,
        # which duplicates what the tabu memory already does; the bias mode lets
        # the same centrality gain reorder the moves that were scanned, which the
        # memory does not cover. Both are offered so the search, not the author,
        # decides which channel the information should use.
        params["guidance_mode"] = GUIDANCE_MODE or trial.suggest_categorical(
            "guidance_mode", ["mask", "bias", "both"])
        if params["guidance_mode"] in ("mask", "both"):
            params["candidate_fraction"] = trial.suggest_float(
                "candidate_fraction", 0.05, 1.0)
        else:
            # Scanned in full; recorded so best_params.pkl is self-describing.
            params["candidate_fraction"] = 1.0
        if params["guidance_mode"] in ("bias", "both"):
            # In standard deviations of the candidate S' within an iteration, so
            # the same value means the same thing at every n. A pilot on ten
            # n=50 d=40% graphs put the useful range around 0.1-0.5 and flat
            # above it; the ceiling is set well past that so a flat optimum is
            # visible as one rather than clipped into a boundary artefact.
            # Log scale, floored at 0.01 rather than 1e-3: the floor is already
            # indistinguishable from no guidance at all, and dropping it three
            # decades lower only moves the sampler's median below the band the
            # pilot found useful, spending trials to re-measure "off".
            params["bias_strength"] = trial.suggest_float(
                "bias_strength", 0.01, BIAS_MAX, log=True)
        else:
            params["bias_strength"] = 0.0
    return params


def objective(trial):
    params = suggest(trial)
    # `centrality_type` is pinned rather than suggested and `weights` is a dict
    # assembled from four separate suggestions, so neither appears in
    # `study.best_params` -- which is what `save_best` pickles when this attribute
    # is missing. Without it the guided arms would write a pickle the runner
    # cannot load (no `centrality_type`) or, worse for the mixture arm, one that
    # loads and silently falls back to uniform weights.
    trial.set_user_attr("resolved_params", params)

    res, seen = [], []
    for step, batch in enumerate(BATCHES, start=1):
        tasks = [(A, params, METRIC) for A in batch]
        res.extend(hc.map_graphs(evaluate_graph, tasks, GRAPH_WORKERS))
        seen.extend(batch)

        value, constraint, cstats = hc.fold_results(res, seen, WEIGHTING, FEASIBILITY)
        # Recorded every batch, not only at the end, so a pruned trial still
        # tells the sampler whether it was collapsing.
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
