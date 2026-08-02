#!/usr/bin/env python3
"""Optuna search for the QSA arms.

One script, two arms, switched by `SYM_QSA_VARIANT`, exactly as
`scripts/hyperopt_tabu.py` switches TS and SGTS:

    SYM_QSA_VARIANT=qsa    (default)  plain QSA     -> hyperparameters/qsa_hyperopt*/
    SYM_QSA_VARIANT=sgqsa            guided SGQSA  -> hyperparameters/qsa_centrality_hyperopt*/

The guided space is the unguided space plus exactly the three knobs of
`hyperopt_population.guidance_space`, under the same budget, batching, pruning,
weighting and feasibility handling -- so the arms differ in the guidance and in
nothing else.
"""
import os
import sys
import optuna

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the QSA algorithm
from src.qsa.opt import QSA  # noqa: E402
from src.qsa.qsa_centrality import CentralityQSA, restart_matrices  # noqa: E402
from src.utils.objective import hungarian_decode_feasible  # noqa: E402

import hyperopt_common as hc  # noqa: E402
# Imported rather than re-declared so every guided arm searches identical
# guidance bounds; a second copy of these three lines is how two arms drift.
from hyperopt_population import guidance_space  # noqa: E402

VARIANT = os.environ.get("SYM_QSA_VARIANT", "qsa").lower()
if VARIANT not in ("qsa", "sgqsa"):
    raise SystemExit(f"SYM_QSA_VARIANT must be 'qsa' or 'sgqsa', got {VARIANT!r}")
METHOD = "qsa" if VARIANT == "qsa" else "qsa_centrality"
GUIDED = VARIANT == "sgqsa"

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

# A cap high enough never to bind, so QSA stops on its own convergence test
# rather than on a budget granted by whoever wrote the search space. Frank-Wolfe
# is a descent method with a relative-change stopping test, so its convergence
# axis is `tol`, not the iteration count -- which is why `tol` is tuned below and
# this is merely a backstop. Persisted into the pickle and read by run_qsa.py, so
# tuning and evaluation cannot disagree.
MAX_ITER = 100_000

# Independent restarts inside one evaluation, best-of-``RUNS`` on the objective.
# 4, matching the annealing, tabu and population families: the inner restart
# count is compute handed to a method, and QSA's used to be 1 in both tuning and
# evaluation -- self-consistent, but a quarter of the budget SA was given.
# Persisted into the pickle and read by run_qsa.py.
RUNS = 4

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


def evaluate_graph(A, params, metric, seed):
    """One graph, one configuration -- the unit of work handed to a worker.

    Pure by construction: every input is an argument rather than a module global,
    so the function behaves identically in-process and under any start method.
    The seed is passed explicitly for the same reason -- it used to be read from
    the module-level SEED, which a spawned worker would not have seen.
    """
    # The guidance each restart gets. `None` for the unguided arm; otherwise one
    # matrix per restart, which under "all" is a different centrality measure each
    # time and under "mixture" is the same blended matrix every time.
    matrices = None
    if "centrality_weight" in params:
        matrices = restart_matrices(A, params, params["n_runs"])

    # Barycenter initialisation is deterministic, so its restarts return the
    # identical answer and only the random initialisations can use the budget.
    # Collapsing them is not a budget advantage -- there is nothing to be best of.
    #
    # The rule keys off the guidance as well as the init, because a deterministic
    # init does not make the restarts identical if their guidance differs: under
    # "all" the four barycenter solves differ in their similarity matrix and are
    # four genuinely different solves. Under "mixture", and in the unguided arm,
    # they are one solve repeated and are collapsed.
    varies = matrices is not None and params["centrality_type"] == "all"
    runs = 1 if params["init_method"] == "barycenter" and not varies else params["n_runs"]

    # Best of the restarts on the objective, carrying that run's collapse
    # violation with it -- the violation of the run that was *selected*, not the
    # best violation seen, or a configuration could be credited with the score
    # of one restart and the feasibility of another.
    #
    # Non-degenerate restarts come first and only then does the score decide,
    # which is the inner selection of docs/selection_protocol.md section 2. The
    # predicate is `violation > 0` rather than a call to restart_key, and the two
    # are the same test: collapse_violation is positive exactly when F > n/2 and
    # D > 0, including the D = 0 exemption for the exact automorphisms six of the
    # training graphs admit. Selecting on the score alone here would be actively
    # harmful, because a collapsed restart has a spuriously *low* S'.
    #
    # This matters only for the random initialisations. Barycenter collapses to
    # runs = 1 above, which is the sense in which QSA is the deterministic
    # exception -- init_method is a tuned categorical, so the random arms really
    # do run four restarts and really do need the ordering.
    best = (float("inf"), 0.0)
    best_key = None
    for run in range(runs):
        common = dict(
            max_iter=params["max_iter"],
            tol=params["tol"],
            rng=seed + run,
            verbose=0,
        )
        # The guided arm instantiates the class the guided runner instantiates,
        # so tuning and evaluation cannot diverge in anything but the seed.
        M = None if matrices is None else matrices[run]
        if matrices is None:
            qsa = QSA(**common)
        else:
            qsa = CentralityQSA(
                centrality_weight=params["centrality_weight"],
                centrality_type=params["centrality_type"],
                centrality_division_constant=params["centrality_division_constant"],
                **common,
            )

        result = qsa.solve(A=A, c=params["c"], P0=params["init_method"], M=M)

        # Extract the doubly stochastic matrix P
        P_ds = result["P"]

        # Round to a permutation, falling back to a diagonal-forbidden assignment
        # if the relaxation has collapsed onto the identity -- which under B = A
        # is the global optimum of the unbounded objective, not a rare accident.
        P = hungarian_decode_feasible(P_ds)

        # Score against the configured objective (S or S') and record how far
        # this rounding fell into the collapse; the constraint, not the score,
        # is what drives tuning away from it.
        candidate = hc.score_and_violation(A, P, metric=metric)
        key = (1 if candidate[1] > 0.0 else 0, candidate[0])
        if best_key is None or key < best_key:
            best, best_key = candidate, key

    return best


def objective(trial):
    """Objective function for hyperparameter optimization."""
    # Define the hyperparameters to optimize
    # `c` is the diagonal penalty added to the Frank-Wolfe gradient
    # (grad = -2 A P A + diag(c)), so it is what discourages P from placing mass
    # on the diagonal, i.e. from fixing points. The submitted search bounded it
    # at [1, 30] and the S'-tuned rerun settled at c = 1.0044 -- flat against the
    # floor, which means the bound chose the value rather than the data.
    # Overridable so the floor can be pushed toward the c -> 0 limit (no diagonal
    # penalty at all); below 1 the interesting variation is in orders of
    # magnitude, so the scale switches to logarithmic there.
    c_min = float(os.environ.get("SYM_QSA_C_MIN", 1.0))
    c_max = float(os.environ.get("SYM_QSA_C_MAX", 30.0))
    params = {
        "c": trial.suggest_float("c", c_min, c_max, log=c_min < 1.0),
        "init_method": trial.suggest_categorical(
            "init_method",
            ["barycenter", "random_permutation", "random_doubly_stochastic"],
        ),
        # Frank-Wolfe stops when the relative change falls below `tol`, so this
        # is QSA's convergence axis -- the analogue of the iteration budget the
        # tabu search tunes. Fixing it at 1e-8, as V1 did, fixes how hard QSA is
        # allowed to try; tuning it lets the search decide, which is what every
        # other method's budget parameter now does.
        "tol": trial.suggest_float("tol", 1e-10, 1e-4, log=True),
        "max_iter": MAX_ITER,
        "n_runs": RUNS,
    }
    if GUIDED:
        params.update(guidance_space(trial))

    # Everything the runner needs, budget included, so the pickle and the search
    # cannot disagree about what was tuned.
    trial.set_user_attr("resolved_params", params)

    # One stratified batch at a time, each batch evaluated across GRAPH_WORKERS
    # processes. Pruning is checked between batches, so a hopeless configuration
    # still dies early -- but on a balanced sample of every graph family rather
    # than on whichever family happens to come first in the enumeration. The old
    # loop reported every 5 graphs, which with Hyperband meant most trials were
    # judged on the smallest BA graphs alone: 65 of 512 trials completed.
    res = []
    # The graphs behind `res`, in the same order, so the trial value can weight
    # them. Kept explicitly rather than re-deriving from BATCHES because a
    # pruned trial has seen only a prefix of the batches.
    seen = []
    for step, batch in enumerate(BATCHES, start=1):
        tasks = [(A, params, METRIC, SEED) for A in batch]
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

    hc.save_best(cfg, study, notes="Run with `--metric sprime` to tune against the fixed-point-normalised score.")
    print("Optimization complete!")
