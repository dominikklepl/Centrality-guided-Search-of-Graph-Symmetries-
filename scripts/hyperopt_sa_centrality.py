#!/usr/bin/env python3
import os
import sys
import numpy as np
import optuna

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the annealing algorithm and utilities
from src.annealing.sa_eigenvector_two_step import annealing  # noqa: E402
from src.annealing.hybrid import POLICIES, hybrid_annealing  # noqa: E402
# The one list of measures, so no two guided arms can blend different ones.
from src.tabu.tabu_centrality import CENTRALITIES  # noqa: E402

import hyperopt_common as hc  # noqa: E402
from hyperopt_population import guidance_space  # noqa: E402

# One script, two arms, switched the way `scripts/hyperopt_tabu.py` switches its
# three:
#
#   SYM_SA_VARIANT=sgsa   (default)  guided SGSA   -> hyperparameters/sa_centrality_hyperopt*/
#   SYM_SA_VARIANT=hybrid            SGSA-A        -> hyperparameters/sa_hybrid_hyperopt*/
#
# Plain SA keeps its own script, as it did before, because it shares no guidance
# parameters with either.
VARIANT = os.environ.get("SYM_SA_VARIANT", "sgsa").lower()
if VARIANT not in ("sgsa", "hybrid"):
    raise SystemExit(f"SYM_SA_VARIANT must be 'sgsa' or 'hybrid', got {VARIANT!r}")
METHOD = "sa_centrality" if VARIANT == "sgsa" else "sa_hybrid"

# Set from the CLI in __main__; module level so objective() can read them.
# The default is the adopted V2 objective S'; --metric s is the V1 variant.
METRIC = "sprime"
DATA_DIR = "data/training/"

# get_all_files lives in hyperopt_common so all four searches enumerate the
# training graphs in the same deterministic order.
get_all_files = hc.get_all_files


# Number of trials to run
N_TRIALS = 500
SEED = 42

# Set in __main__ from the CLI: the stratified graph batches and the size of the
# pool that evaluates one batch. See hyperopt_common's module docstring for why
# the cores go here rather than into concurrent trials.
BATCHES = []
GRAPH_WORKERS = 1
# Aggregation convention for the per-graph objective values; see hc.graph_weight.
WEIGHTING = "graph"
# How the fixed-point collapse is kept out of the search; overwritten from the
# CLI in __main__. See hyperopt_common.fold_results.
FEASIBILITY = "constraint"


# SA's stopping protocol: a cap high enough never to bind
# plus a stagnation stop, so runtime is a reported property of the method rather
# than a budget granted by whoever wrote the search space.
#
# The patience sweep found no plateau even at 320000 steps; 40000 is where the
# per-rung gain falls below ~1%. The cap is nominal -- at patience 40000 the
# stop fires long before 1e6 -- and the cooling law T = Tmax / log(5 + step)
# depends on the step index alone, never on the total, so a patience stop does
# not alter the schedule of any step that did run.
#
# Both arms take the same values, so guidance cannot buy budget. Persisted into
# the pickle and read by the runner, so tuning and evaluation cannot disagree.
STEPS = 1_000_000
PATIENCE = 40_000

# Restarts per graph, matching plain SA's `runs=4` in `scripts/hyperopt_sa.py`.
# It used to be left at the old default of 1, which multiplied to four anneals
# only because "all" ran one per centrality measure; `annealing` now spends
# `runs` anneals whatever the blend, so the count has to be stated.
RUNS = 4

#: Steps one plain-SA restart actually spends, per node, at the tuned
#: temperature. Measured on training BA graphs at the adopted
#: `sa_hyperopt` configuration (temp 2.15e-3, patience 40000): 94707 and 76629
#: steps at n=50, 207683 and 227859 at n=100, i.e. 1533-2279 steps per node.
#:
#: It exists because annealing's budget is *data-dependent*: the stagnation stop
#: fires long before the nominal 1e6 cap, so `runs * steps` bounds nothing and a
#: bandit given more restarts would simply be given more compute. The hybrid's
#: hard ceiling is therefore `RUNS * SPEND_PER_NODE * n` steps actually spent --
#: what the plain arm spends on the same graph -- enforced inside
#: `hybrid_annealing` via `step_budget`, and 2000 is the middle of the measured
#: band. The probe reports both arms' `steps_used` so the equalisation is
#: checked rather than assumed.
SPEND_PER_NODE = int(os.environ.get("SYM_SA_SPEND_PER_NODE", 2000))


def step_budget(n):
    """The hybrid's hard ceiling on steps spent, for a graph of `n` nodes."""
    return RUNS * SPEND_PER_NODE * n


#: How the ceiling may be split. As in `scripts/hyperopt_tabu.py`, four arms
#: make `runs=4` one pull each and no pull left to exploit with, so 8 is the
#: floor; every value divides a `step_budget` that is a multiple of 8000n.
HYBRID_RUNS = (8, 10, 16, 20, 25, 32, 40, 50)


def evaluate_graph(A, params, metric):
    """One graph, one configuration -- the unit of work handed to a worker.

    Pure by construction: every input is an argument rather than a module global,
    so the function behaves identically in-process and under any start method.
    """
    if "policy" in params:
        return _evaluate_hybrid(A, params, metric)

    best_state, _ = annealing(
        a=A,
        b=None,
        temp=params["temp"],
        steps=STEPS,
        runs=RUNS,
        patience=PATIENCE,
        # See scripts/hyperopt_sa.py: the cap is enforced inside the anneal, so
        # plain and guided SA search the same admissible space.
        fp=hc.max_fixed_points(A.shape[0]),
        division_constant=params["division_constant"],
        probability_constant=params["probability_constant"],
        centrality_type=params["centrality_type"],
        weights=params["weights"],
    )

    # `(value, collapse violation)`. The value is the honest metric even when
    # the solution collapsed; keeping the collapse out of the search is the
    # constraint's job, not the score's. Evaluation applies neither.
    return hc.score_and_violation_from_perm(A, best_state, metric=metric)


def _evaluate_hybrid(A, params, metric):
    """The guided-bandit arm on one graph, at the plain arm's own spend."""
    n = A.shape[0]
    b = step_budget(n)
    runs = int(params["runs"])
    best_state, _ = hybrid_annealing(
        A,
        temp=params["temp"],
        # Per-restart cap, derived from the ceiling rather than searched: the
        # split is the hybrid's question, the total is not its to choose.
        steps=b // runs,
        runs=runs,
        patience=PATIENCE,
        fp=hc.max_fixed_points(n),
        division_constant=params["division_constant"],
        centrality_type=params["centrality_type"],
        weights=params["weights"],
        arms=params["arms"],
        policy=params["policy"],
        r0_frac=params.get("r0_frac", 0.5),
        ucb_c=params.get("ucb_c", 1.0),
        budget=runs * (b // runs),
        # The binding one: steps *spent*, not steps offered. See SPEND_PER_NODE.
        step_budget=b,
    )
    return hc.score_and_violation_from_perm(A, best_state, metric=metric)


def _hybrid_params(trial):
    """The hybrid's own space: how to split the spend, and what to choose among.

    Three groups and no more, matching `scripts/hyperopt_tabu.py`: the split
    (`runs`), the arm definitions, and one policy hyperparameter. The total spend
    is absent from the space by construction -- it is the dimension along which
    this arm could otherwise buy compute.

    The arms differ along annealing's two guidance axes, which are not
    interchangeable: `probability_constant` is the floor of the proposal
    distribution (larger is flatter, i.e. weaker) and `division_constant` its
    peakedness. `guide_lo`/`guide_hi` search the first at a shared matrix;
    `peaked` holds the strength at `guide_hi` and sharpens the matrix instead, so
    the second mechanism is reachable. `plain` is the unguided annealer, listed
    first because ties go to the lowest index.

    `centrality_type` is pinned to `"mixture"` rather than taken from the shared
    `guidance_space`: the alternative there is `"all"`, which cycles the four
    measures across restarts, and `hybrid_annealing` refuses it -- a matrix that
    changes per pull is a second per-pull axis the selector cannot separate from
    the arm. Nothing is lost, since a mixture at a simplex vertex is
    single-centrality guidance.
    """
    runs = trial.suggest_categorical("runs", list(HYBRID_RUNS))

    # Ordered by construction, so TPE never spends trials on the half of the
    # space where the two guided arms are swapped and therefore identical.
    pc_hi = trial.suggest_float("pc_hi", 1e-3, 1.0, log=True)   # stronger
    pc_lo = pc_hi * trial.suggest_float("pc_ratio", 2.0, 100.0, log=True)
    dc = trial.suggest_float("division_constant", 1e-3, 1.0, log=True)
    peak_scale = trial.suggest_float("peak_scale", 0.02, 0.5, log=True)

    policy = trial.suggest_categorical("policy", ["racing", "ucb1"])
    params = {
        "runs": runs,
        "policy": policy,
        "arms": (
            ("plain", None, 1.0, 0.0),
            ("guide_lo", "guided", 1.0, min(pc_lo, 10.0)),
            ("guide_hi", "guided", 1.0, pc_hi),
            ("peaked", "guided", peak_scale, pc_hi),
        ),
        "division_constant": dc,
        "centrality_type": "mixture",
        "weights": {c: trial.suggest_float(f"w_{c}", 0.0, 1.0)
                    for c in CENTRALITIES},
        # Recorded so best_params.pkl is self-describing; the runner reads them.
        "steps": None,
        "patience": PATIENCE,
        "spend_per_node": SPEND_PER_NODE,
        "plain_runs": RUNS,
    }
    if policy == "racing":
        params["r0_frac"] = trial.suggest_float("r0_frac", 0.2, 0.8)
    else:
        params["ucb_c"] = trial.suggest_float("ucb_c", 0.1, 2.0, log=True)
    return params


def objective(trial):
    """Objective function for hyperparameter optimization."""
    # Define the hyperparameters to optimize
    # Bounds default to 1e-5..1e-1 and are overridable with SYM_TEMP_MIN /
    # SYM_TEMP_MAX; see hyperopt_common.temp_range. The guidance ranges below
    # are left exactly as in V1, so any change in the tuned guidance strength
    # is attributable to the corrected acceptance rule rather than to a
    # different search space.
    t_lo, t_hi = hc.temp_range()
    if VARIANT == "hybrid":
        # Temperature is shared by every arm -- it is the annealer, not the
        # guidance, so racing over it would be per-instance hyperparameter
        # search rather than per-instance guidance selection.
        params = {"temp": trial.suggest_float("temp", t_lo, t_hi, log=True)}
        params.update(_hybrid_params(trial))
        trial.set_user_attr("resolved_params", params)
        return _run_batches(trial, params)

    params = {
        "temp": trial.suggest_float("temp", t_lo, t_hi, log=True),
        "probability_constant": trial.suggest_float("probability_constant", 0.001, 10.0, log=True),
    }
    # The blend mode and the weights it conditions on, shared verbatim with every
    # other guided arm; `division_constant` is annealing's name for the shape
    # constant the population arms call `centrality_division_constant`, and the
    # bounds were already identical.
    # SGSA takes no guidance weight: the similarity matrix *is* the move proposal
    # distribution, whose strength is set by `division_constant` against the
    # `probability_constant` floor, so there is nothing for a weight to scale.
    params.update(
        guidance_space(trial, dc_key="division_constant", with_weight=False)
    )

    # The budget travels with the tuned configuration, so the runner cannot
    # evaluate at a different one than the search selected under.
    params["steps"] = STEPS
    params["patience"] = PATIENCE
    params["runs"] = RUNS
    trial.set_user_attr("resolved_params", params)
    return _run_batches(trial, params)


def _run_batches(trial, params):
    """Evaluate one configuration over the stratified batches, with pruning.

    Shared by both arms so they cannot differ in how a trial is scored, reported
    or pruned -- the only thing that may differ between them is `evaluate_graph`.
    """
    # One stratified batch at a time, each batch evaluated across GRAPH_WORKERS
    # processes. Pruning is checked between batches, so a hopeless configuration
    # still dies early -- but on a balanced sample of every graph family rather
    # than on whichever family happens to come first in the enumeration. The old
    # loop reported every 5 graphs, which with Hyperband meant most trials were
    # judged on the smallest BA graphs alone: 26 of 512 trials completed.
    res = []
    # The graphs behind `res`, in the same order, so the trial value can weight
    # them. Kept explicitly rather than re-deriving from BATCHES because a
    # pruned trial has seen only a prefix of the batches.
    seen = []
    for step, batch in enumerate(BATCHES, start=1):
        tasks = [(A, params, METRIC) for A in batch]
        res.extend(hc.map_graphs(evaluate_graph, tasks, GRAPH_WORKERS))
        seen.extend(batch)

        # No prune check after the final batch: the trial is finished, and
        # pruning it there would discard a complete observation.
        value, constraint, cstats = hc.fold_results(res, seen, WEIGHTING, FEASIBILITY)
        # Recorded every batch, not only at the end, so a pruned trial still
        # tells the sampler whether it was collapsing.
        hc.record_constraint(trial, constraint, cstats)

        if step < len(BATCHES):
            trial.report(value, step)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return value


# Main execution when script is run directly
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
    if VARIANT == "hybrid":
        # The spend is what is held fixed here, not the nominal cap: printing
        # STEPS would misreport what this search does.
        print(f"  spend     : {RUNS} x {SPEND_PER_NODE} x n steps, split over "
              f"runs in {list(HYBRID_RUNS)} (n=100 -> {step_budget(100)})")
        print(f"  arms      : plain, guide_lo, guide_hi, peaked; "
              f"policies {list(POLICIES)}")
    print(f"  steps     : {STEPS} cap, patience {PATIENCE}")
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
                 notes=f"Annealing, variant {VARIANT}. Run with `--metric sprime` "
                       f"to tune against the fixed-point-normalised score.")
    print("Optimization complete!")
