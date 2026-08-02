"""Shared Optuna search machinery for PSO, ACO, DE and their guided variants.

Six methods, one file, for the same reason the six ``run_*.py`` entry points
share a driver: an ablation that compares a guided method with its unguided
counterpart is only interpretable if both were tuned under identical conditions,
and independent copies of a search script drift.

Two decisions are deliberate and are what keep the ablation clean:

**The iteration budget is not tuned.** ``max_iter``, ``patience`` and the inner
restart count are fixed at the values below, identical for both arms of a family
(patience differs *between* families, at the plateau each was measured to reach,
which is a property of the method rather than of the ablation). Letting the search
choose them would let one arm buy a larger budget than the other and report the
difference as an effect of guidance -- which is precisely the failure compute-08
found in the original runners, where the unguided PSO ran 150x the guided one's
iterations. Fixing the budget means a tuned configuration differs from another
only in how it spends a common allowance.

**The guided arms search the guidance parameters and nothing else extra.** The
guided space is the unguided space plus ``guidance_space`` below -- the strength,
the shape, and how the four centrality measures are combined. Every other bound
is shared, so a guided win cannot come from a wider search space over the common
parameters. ``guidance_space`` is the single declaration of that space for
*every* guided arm in the project, annealing and tabu and QSA included, so no two
arms can be handed different guidance bounds.

Everything else -- graph enumeration order, the stratified batches, the
``F > n/2`` rejection, pruning at batch boundaries -- comes from
``hyperopt_common``, so these searches are directly comparable with the annealing,
GA, QSA and BASIN ones.
"""

import os
import sys
from typing import Callable, Dict

import numpy as np
import optuna

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import hyperopt_common as hc  # noqa: E402
from src.utils.objective import CENTRALITY_TYPES, GUIDANCE_BLENDS  # noqa: E402

# Fixed for every method and both arms. Overridable only through the
# environment, so that changing the budget is a deliberate, recorded act rather
# than something a search can do to itself.
MAX_ITER = int(os.environ.get("SYM_POP_MAX_ITER", 40_000))

# Patience is per family, because the stopping sweep of 2026-08-01 found the two
# families plateau at different points: PSO is flat by 3200 (delta < 0.0004) and
# DE from 800, so 1600 is a doubling of the observed plateau. The old shared 400
# stopped both well inside their descent. A single environment override still
# forces one value on every family, for the sweeps that need that.
_PATIENCE_DEFAULTS = {"pso": 3200, "aco": 1600, "de": 1600}


def patience_for(family: str) -> int:
    override = os.environ.get("SYM_POP_PATIENCE")
    return int(override) if override else _PATIENCE_DEFAULTS[family]


# Independent restarts inside one evaluation, best-of-``RUNS`` on the reported
# objective. 4, matching the annealing and tabu families: the inner restart count
# is compute handed to a method, so a method given one restart where another gets
# four is compared at a handicap. Persisted into the pickle and read by
# src/utils/run_method.py, so tuning and evaluation cannot disagree.
RUNS = 4

# 500, matching the annealing, GA, QSA and BASIN searches. Search effort is a
# resource like the iteration budget: a method tuned over fewer trials is
# compared at a handicap, and the comparison then measures how long each search
# ran rather than how good each method is.
N_TRIALS = 500
SEED = 42


def guidance_space(
    trial,
    dc_key: str = "centrality_division_constant",
    with_weight: bool = True,
    dc_bounds: tuple = (1e-3, 10.0),
) -> Dict:
    """The only parameters a guided arm searches beyond its unguided counterpart.

    Three knobs and one conditional: how strong the guidance is, how peaked the
    similarity matrix is, and how the four centrality measures are combined --
    best-of-four across the restarts, or one matrix blended from all four with
    free weights (see ``src.utils.objective.guidance_schedule``).

    The blend used to be an authorial decision that differed per arm: SGSA pinned
    ``"all"``, SGTS offered both as two separate studies, and the population arms
    searched a single-centrality categorical. That last option is the weakest of
    the three -- it picks one measure for the whole training set -- and it is
    dropped rather than kept as a third mode, because a mixture at a simplex
    vertex *is* single-centrality guidance. The space below therefore strictly
    contains the one it replaces, and no trial budget is spent re-searching a
    face of the mixture simplex.

    ``dc_key`` names the division constant, which SGSA's implementation calls
    ``division_constant`` and everything else calls
    ``centrality_division_constant``. The bounds are identical either way, so
    this is a name adapter and not a second space.

    ``with_weight`` is False for SGSA alone: there the similarity matrix *is* the
    move proposal distribution rather than a term added to an objective, so there
    is no separate weight to scale it by, and suggesting one would leave TPE a
    dimension that changes nothing.

    ``dc_bounds`` is the one place an arm may differ, and only SGTS uses it: its
    ``beta`` was tuned over 1e-3..1 and that arm is working, so it keeps the
    bound it was measured under rather than being silently handed a wider space
    on the way through this refactor.
    """
    dc_lo, dc_hi = dc_bounds
    params = {
        dc_key: trial.suggest_float(dc_key, dc_lo, dc_hi, log=True),
        "guidance_blend": trial.suggest_categorical(
            "guidance_blend", list(GUIDANCE_BLENDS)
        ),
    }
    if with_weight:
        params["centrality_weight"] = trial.suggest_float(
            "centrality_weight", 0.01, 5.0, log=True
        )
    if params["guidance_blend"] == "mixture":
        # Free and unnormalised; blend_similarity normalises them, so only the
        # ratios matter and TPE never has to satisfy a constraint.
        params["weights"] = {
            c: trial.suggest_float(f"w_{c}", 0.0, 1.0) for c in CENTRALITY_TYPES
        }
    else:
        params["weights"] = None
    # The runners read `centrality_type`; the blend is what it now names.
    params["centrality_type"] = params["guidance_blend"]
    return params


def pso_space(trial) -> Dict:
    # The inertia weight is annealed from `inertia_weight` to
    # `inertia_weight_final`. The final value is expressed as a fraction of the
    # initial one so the search cannot propose an increasing schedule, which
    # inverts the intended explore-then-refine behaviour.
    w0 = trial.suggest_float("inertia_weight", 0.4, 1.0)
    return {
        "n_particles": trial.suggest_int("n_particles", 10, 60),
        "inertia_weight": w0,
        "inertia_weight_final": w0 * trial.suggest_float("inertia_decay", 0.2, 1.0),
        "cognitive_weight": trial.suggest_float("cognitive_weight", 0.1, 3.0),
        "social_weight": trial.suggest_float("social_weight", 0.1, 3.0),
        "v_max": trial.suggest_float("v_max", 0.01, 1.0, log=True),
    }


def aco_space(trial) -> Dict:
    return {
        "n_ants": trial.suggest_int("n_ants", 10, 80),
        "alpha": trial.suggest_float("alpha", 0.1, 5.0),
        # beta scales the heuristic, which is the constant 1 in the unguided arm.
        # It is searched there too, so that both arms have the same number of
        # free parameters over the shared space even though it is inert without
        # a heuristic to scale.
        "beta": trial.suggest_float("beta", 0.1, 5.0),
        "rho": trial.suggest_float("rho", 0.005, 0.5, log=True),
    }


def de_space(trial) -> Dict:
    return {
        "pop_size": trial.suggest_int("pop_size", 10, 80),
        "F": trial.suggest_float("F", 0.1, 1.5),
        "CR": trial.suggest_float("CR", 0.05, 1.0),
    }


SPACES = {"pso": pso_space, "aco": aco_space, "de": de_space}


def evaluate_graph(A, params, metric, optimize, seed):
    """One graph, one configuration -- the unit of work handed to a worker.

    Pure by construction: every input is an argument rather than a module
    global, so it behaves identically in-process and under any start method.
    """
    # `guidance_blend` is the searched name of the mode and is carried in
    # `resolved_params` for the runner and the diagnostics; the optimiser reads
    # the same value under `centrality_type`, so passing both would be an
    # unexpected keyword.
    call = {k: v for k, v in params.items() if k != "guidance_blend"}
    P, _, _ = optimize(A, seed=seed, **call)
    # Rescored here rather than trusting the optimiser's own value, so the
    # objective stays selectable (S vs S') and the collapse violation comes from
    # the same code path as every other method's search. The value is the honest
    # metric even for a collapsed solution; the constraint handles feasibility.
    return hc.score_and_violation(A, P, metric=metric)


def build_objective(family: str, optimize: Callable, guided: bool, state: Dict):
    """Optuna objective for one method. ``state`` carries the CLI-set globals."""

    def objective(trial):
        params = SPACES[family](trial)
        if guided:
            params.update(guidance_space(trial))
        params["max_iter"] = MAX_ITER
        params["patience"] = patience_for(family)
        params["n_runs"] = RUNS
        params["metric"] = state["metric"]

        # The full configuration, so save_best pickles something complete even
        # for parameters a later trial might not sample.
        trial.set_user_attr("resolved_params", params)

        res = []
        # The graphs behind `res`, in the same order, so the trial value can
        # weight them. Kept explicitly rather than re-derived from the batches
        # because a pruned trial has seen only a prefix of them.
        seen = []
        for step, batch in enumerate(state["batches"], start=1):
            tasks = [
                (A, params, state["metric"], optimize, state["seed"]) for A in batch
            ]
            res.extend(hc.map_graphs(evaluate_graph, tasks, state["workers"]))
            seen.extend(batch)

            # No prune check after the final batch: the trial is complete, and
            # pruning it there would discard a full observation.
            value, constraint, cstats = hc.fold_results(
                res, seen, state["weighting"], state["feasibility"]
            )
            # Recorded every batch, not only at the end, so a pruned trial still
            # tells the sampler whether it was collapsing.
            hc.record_constraint(trial, constraint, cstats)

            if step < len(state["batches"]):
                trial.report(value, step)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        return value

    return objective


def run(method: str, family: str, optimize: Callable, guided: bool) -> None:
    """Body of every ``scripts/hyperopt_{pso,aco,de}[_centrality].py``."""
    cfg = hc.parse_args(method, default_trials=N_TRIALS, default_seed=SEED)

    print(f"==== {cfg.method} hyperparameter search ====")
    print(f"  objective : {cfg.metric}")
    print(f"  weighting : {cfg.weighting}")
    print(f"  trials    : {cfg.trials}")
    print(f"  storage   : {cfg.storage or 'in-memory'}")
    print(f"  output    : {cfg.output_dir}")
    print(
        f"  budget    : max_iter={MAX_ITER} patience={patience_for(family)} "
        f"runs={RUNS} (fixed, not tuned)"
    )
    print(f"  guided    : {guided}")

    batches = hc.load_graph_batches(dir=cfg.data_dir, n_batches=cfg.prune_batches)
    print(
        f"  graphs    : {sum(len(b) for b in batches)} in "
        f"{len(batches)} batches of {[len(b) for b in batches]}"
    )
    print(f"  workers   : {cfg.graph_workers} per batch ({hc.start_method()} start)")
    print(f"  pruner    : {cfg.pruner}")

    state = {
        "metric": cfg.metric,
        "weighting": cfg.weighting,
        "feasibility": cfg.feasibility,
        "seed": cfg.seed,
        "batches": batches,
        "workers": cfg.graph_workers,
    }

    study = hc.build_study(cfg)

    # cfg.trials is a total, not an increment: this search may be a
    # continuation resubmission into an existing journal. See
    # hyperopt_common.remaining_trials.
    todo = hc.remaining_trials(cfg, study)
    print(f"  trials    : {todo} remaining of {cfg.trials} target")

    study.optimize(
        build_objective(family, optimize, guided, state),
        n_trials=todo,
        n_jobs=cfg.n_jobs,
        show_progress_bar=cfg.n_jobs == 1,
    )

    hc.save_best(
        cfg,
        study,
        notes=(
            f"Iteration budget fixed at max_iter={MAX_ITER}, "
            f"patience={patience_for(family)}, n_runs={RUNS} for both ablation "
            "arms of this family; see the module docstring of "
            "scripts/hyperopt_population.py."
        ),
    )
    print("Optimization complete!")
