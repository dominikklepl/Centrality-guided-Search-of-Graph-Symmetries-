#!/usr/bin/env python3
"""Optuna search for the tabu-search arms.

One script, two arms, switched by `SYM_TABU_VARIANT`:

    SYM_TABU_VARIANT=tabu   (default)  plain TS      -> hyperparameters/tabu_hyperopt*/
    SYM_TABU_VARIANT=sgts              guided SGTS   -> hyperparameters/tabu_centrality_hyperopt*/

exactly the way `pbs/hyperopt_ga.pbs` switches the GA arms. Everything else --
batching, pruning, weighting, storage, the `--metric` choice between S and S' --
comes from `hyperopt_common`, so this search enumerates the training graphs in
the same order as the other four.

The iteration budget is a tuned parameter here rather than a fixed constant; see
`.neuroflow/reasoning/general.json` entry 14 for why it is not matched to SA's
evaluated-move count.
"""

import os
import sys

import optuna

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.tabu.tabu import robust_tabu  # noqa: E402
from src.tabu.tabu_centrality import CENTRALITIES, guided_tabu  # noqa: E402

import hyperopt_common as hc  # noqa: E402

# Pin how the guidance acts, instead of searching it. `bias` is the mode that
# matches SGSA: SA biases its proposal distribution over the whole
# neighbourhood, and the bias mode biases the ranking over the whole
# neighbourhood, so pinning it makes SGTS-vs-TS the same ablation as
# SGSA-vs-SA. The mask mode is the one with no SA counterpart -- it deletes
# moves from view, which SA never does -- and searching all three splits the
# trial budget three ways over a question the mechanism already answers.
GUIDANCE_MODE = os.environ.get("SYM_TABU_GUIDANCE_MODE", "").lower() or None
if GUIDANCE_MODE not in (None, "mask", "bias", "both"):
    raise SystemExit(
        f"SYM_TABU_GUIDANCE_MODE must be mask|bias|both, got {GUIDANCE_MODE!r}")

VARIANT = os.environ.get("SYM_TABU_VARIANT", "tabu").lower()
if VARIANT not in ("tabu", "sgts", "sgts_mix"):
    raise SystemExit(
        f"SYM_TABU_VARIANT must be 'tabu', 'sgts' or 'sgts_mix', got {VARIANT!r}")
METHOD = "tabu" if VARIANT == "tabu" else "tabu_centrality"

# Cap on tr(P). `None` means n-2, which is what `src/annealing/sa.py:annealing`
# uses and what `run_tabu.py` and `run_tabu_centrality.py` already pass at
# evaluation: it bars the identity and nothing else.
#
# This was 0 -- fixed points banned outright during the search -- because taboo
# search tuned without the ban reaches mean F = 14.8 at n <= 100 on the test set
# (2026-07-31) while every other method sits at 0.6-3.9, so part of its advantage
# came from a regime none of the others occupy. But banning them made the search
# and the evaluation disagree, and held TS to a constraint SA does not face, so
# the ablation was no longer measuring the same thing across methods. The
# decision (Dominik, 2026-08-01) is to give TS exactly SA's cap in both stages
# and to report mean F alongside S' so the reader can see the regime each method
# occupies. The search-only `F > n/2` rejection in `objective_score_from_perm`
# still applies here, identically to every other method.
_MAX_FP_ENV = os.environ.get("SYM_TABU_MAX_FP", "").strip()
MAX_FIXED_POINTS = int(_MAX_FP_ENV) if _MAX_FP_ENV else None

# Independent random starts inside one search call, fixed rather than tuned so
# the per-run budget matches SA, which hard-codes runs=4 in both its arms
# (`run_annealing.py:83`, `scripts/hyperopt_sa.py:56`). Not to be confused with
# the 5 recorded runs per test graph that every method gets.
RUNS = 4

# Iteration budget. Fixed, never tuned, and shared by both arms.
#
# Tuning it did two kinds of damage. Between the arms, the V2 searches picked
# 19458 iterations for TS and 3315 for SGTS, so the ablation compared a six-fold
# budget difference and called the result an effect of guidance. Between the
# methods, it let the one new baseline buy compute that the incumbents cannot:
# SA and SGSA share a hard-coded step count (neither search suggests `steps`),
# QSA and BASIN have fixed `max_iter`, and pso/aco/de share SYM_POP_MAX_ITER for
# exactly this reason -- see hyperopt_population's docstring, and compute-08,
# where the unguided PSO ran 150x the guided arm's iterations.
#
# 5000 is chosen by wall time against SA, not by iteration count. Iteration
# counts are not comparable across method families: one SA step is one evaluated
# move, one tabu iteration scans the whole n^2/2 swap neighbourhood, so matching
# the counts would leave TS with ~24 iterations at n=50. Measured on umbriel over
# the 60 training graphs, SA's tuned configuration (steps=30000, runs=4) takes a
# median 0.99s at n=20, 1.71s at n=50 and 3.05s at n=100; tabu's per-iteration
# cost is constant, measured at 0.20/0.18/0.22 times SA per 1000 iterations, so
# 5000 puts TS within a few percent of SA's wall time at every size. That is the
# budget the paper reports, and the sentence it supports is that tabu search was
# given the reference method's wall-clock allowance rather than its step count.
_ITER_ENV = os.environ.get("SYM_TABU_ITERATIONS", "").strip()
FIXED_ITERATIONS = int(_ITER_ENV) if _ITER_ENV else 5000

# Stagnation stop, in iterations without an improvement of the incumbent best.
# Stock Ro-TS has none, so the cap has to be set to whatever the slowest graph in
# the corpus needs and every other graph pays for it. Because the incumbent is
# monotone in the budget, a stagnation stop can only ever discard iterations that
# had produced nothing -- which is what makes a cap large enough for the whole
# corpus to converge affordable. Fixed and shared by both arms, exactly like the
# cap itself, so guidance still cannot buy a larger budget.
_PATIENCE_ENV = os.environ.get("SYM_TABU_PATIENCE", "").strip()
PATIENCE = int(_PATIENCE_ENV) if _PATIENCE_ENV else None

METRIC = "s"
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
        fp=MAX_FIXED_POINTS,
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

    # The >n/2 fixed-point rejection of the search stage is applied inside
    # objective_score_from_perm; evaluation never applies it.
    return hc.objective_score_from_perm(A, best_state, metric=metric)


def suggest(trial):
    """The search space. The budget is not in it -- see FIXED_ITERATIONS."""
    params = {
        "iterations": FIXED_ITERATIONS,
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
    if VARIANT in ("sgts", "sgts_mix"):
        params["beta"] = trial.suggest_float("beta", 1e-3, 1.0, log=True)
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
                "bias_strength", 0.01, 3.0, log=True)
        else:
            params["bias_strength"] = 0.0
    if VARIANT == "sgts":
        # Pinned, not searched. SGSA hard-codes "all" and spends one run per
        # centrality per graph; tuning a single categorical instead picked one
        # measure for the whole training set, which is a weaker guidance than
        # SGSA gets and made the guided/unguided ablation asymmetric between the
        # two methods.
        params["centrality_type"] = "all"
    elif VARIANT == "sgts_mix":
        params["centrality_type"] = "mixture"
        # Weights are free and unnormalised; mixture_similarity normalises them,
        # so only their ratios matter and TPE never has to satisfy a constraint.
        # A simplex vertex reproduces single-centrality guidance exactly, so this
        # space strictly contains the `sgts` space rather than competing with it.
        params["weights"] = {
            c: trial.suggest_float(f"w_{c}", 0.0, 1.0) for c in CENTRALITIES
        }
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

        if step < len(BATCHES):
            trial.report(hc.aggregate(res, seen, WEIGHTING), step)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return hc.aggregate(res, seen, WEIGHTING)


if __name__ == "__main__":
    cfg = hc.parse_args(METHOD, default_trials=N_TRIALS, default_seed=SEED)
    METRIC = cfg.metric
    WEIGHTING = cfg.weighting
    DATA_DIR = cfg.data_dir
    SEED = cfg.seed

    print(f"==== {cfg.method} hyperparameter search ====")
    print(f"  variant   : {VARIANT}")
    print(f"  objective : {cfg.metric}")
    print(f"  weighting : {cfg.weighting}")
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

    study.optimize(
        objective,
        n_trials=cfg.trials,
        n_jobs=cfg.n_jobs,
        show_progress_bar=cfg.n_jobs == 1,
    )

    hc.save_best(cfg, study,
                 notes=f"Tabu search, variant {VARIANT}. Run with `--metric sprime` "
                       f"to tune against the fixed-point-normalised score.")
    print("Optimization complete!")
