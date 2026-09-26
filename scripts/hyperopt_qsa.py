#!/usr/bin/env python3
"""Optuna search for the QSA arms.

One script, three arms, switched by `SYM_QSA_VARIANT`:

    SYM_QSA_VARIANT=qsa    (default)  plain QSA     -> hyperparameters/qsa_hyperopt*/
    SYM_QSA_VARIANT=sgqsa            guided SGQSA  -> hyperparameters/qsa_centrality_hyperopt*/
    SYM_QSA_VARIANT=hybrid           SGQSA-A       -> hyperparameters/qsa_hybrid_hyperopt*/

The guided space is the unguided space plus the three knobs of
`hyperopt_population.guidance_space`, under the same budget, batching, pruning,
weighting and feasibility handling, so the arms differ only in the guidance.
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
from src.qsa.hybrid import POLICIES, STOCHASTIC_INITS, hybrid_qsa  # noqa: E402
from src.qsa.qsa_centrality import CentralityQSA, restart_matrices  # noqa: E402
from src.tabu.tabu_centrality import CENTRALITIES  # noqa: E402
from src.utils.objective import hungarian_decode_feasible  # noqa: E402

import hyperopt_common as hc  # noqa: E402
# Imported rather than re-declared so every guided arm searches identical bounds.
from hyperopt_population import guidance_space  # noqa: E402

VARIANT = os.environ.get("SYM_QSA_VARIANT", "qsa").lower()
if VARIANT not in ("qsa", "sgqsa", "hybrid"):
    raise SystemExit(
        f"SYM_QSA_VARIANT must be 'qsa', 'sgqsa' or 'hybrid', got {VARIANT!r}")
METHOD = {"qsa": "qsa", "sgqsa": "qsa_centrality",
          "hybrid": "qsa_hybrid"}[VARIANT]
GUIDED = VARIANT == "sgqsa"

# Set from the CLI in __main__; module level so objective() can read them.
METRIC = "sprime"
DATA_DIR = "data/training/"

# In hyperopt_common so every search enumerates the graphs in the same order.
get_all_files = hc.get_all_files


# Number of trials to run
N_TRIALS = 500
SEED = 42

# A cap high enough never to bind, so QSA stops on its own convergence test.
# Frank-Wolfe's convergence axis is `tol`, tuned below; this is a backstop.
# Persisted into the pickle and read by run_qsa.py.
MAX_ITER = 100_000

# Independent restarts inside one evaluation, best-of-``RUNS`` on the objective.
# Persisted into the pickle and read by run_qsa.py.
#
# 4, the count every other reported method uses, so that a reported QSA result
# is best-of-4 like the rest. It was 12 until 2026-09-26, chosen to fund the
# SGQSA-A bandit below; that arm is unreported, and a reported arm carrying 3x
# the restarts of its competitors for its sake was the wrong way round.
RUNS = 4

# The unreported SGQSA-A bandit keeps the ceiling it was designed around: at
# 4 restarts the ceiling would be 100 iterations, one pull per arm with nothing
# left to exploit with. Decoupled from RUNS so the bandit still runs; it is no
# longer at the plain arm's own spend.
HYBRID_SPEND_RUNS = 12

#: Frank-Wolfe iterations one plain-QSA restart actually spends at the adopted
#: tuned configuration (c = 1.597, tol = 1.23e-9): measured 13-34, mean 19, and
#: flat in n -- 0.28/node at n=50 against 0.20/node at n=100 -- so a per-node
#: constant would hand the hybrid 5x more compute at n=100 than the plain arm.
#:
#: QSA stops on `tol`, decades below `MAX_ITER`, so `runs * max_iter` bounds
#: nothing and a bandit given more restarts would simply be given more compute.
#: The ceiling is `HYBRID_SPEND_RUNS * ITER_PER_RESTART` iterations actually spent, enforced
#: inside `hybrid_qsa` via `iter_budget`. 25 rather than the mean 19 is the top
#: of the measured band, so a restart that runs long is still fully funded.
ITER_PER_RESTART = int(os.environ.get("SYM_QSA_ITER_PER_RESTART", 25))


def iter_budget(n):
    """The hybrid's hard ceiling on Frank-Wolfe iterations.

    `n` is accepted and ignored: the measured spend is flat in it.
    """
    return HYBRID_SPEND_RUNS * ITER_PER_RESTART


#: How the ceiling may be split. Four arms make `runs=4` one pull each with none
#: left to exploit with, so the floor is above that; every value divides
#: `iter_budget()` exactly, and a split finer than 30 puts a pull under 10
#: iterations, which is not a solve.
HYBRID_RUNS = (10, 12, 15, 20, 25, 30)

# Set in __main__ from the CLI: the stratified graph batches and the pool size
# that evaluates one batch.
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
    if "policy" in params:
        return _evaluate_hybrid(A, params, metric, seed)

    # The guidance each restart gets. `None` for the unguided arm; otherwise one
    # matrix per restart, which under "all" is a different centrality measure each
    # time and under "mixture" is the same blended matrix every time.
    matrices = None
    if "centrality_weight" in params:
        matrices = restart_matrices(A, params, params["n_runs"])

    # Barycenter initialisation is deterministic, so its restarts return the
    # identical answer unless the guidance varies between them: under "all" the
    # matrix differs per restart and the solves are genuinely different, under
    # "mixture" and in the unguided arm they are one solve repeated.
    varies = matrices is not None and params["centrality_type"] == "all"
    runs = 1 if params["init_method"] == "barycenter" and not varies else params["n_runs"]

    # Best of the restarts, carrying the selected run's own collapse violation
    # rather than the best violation seen. Non-degenerate restarts come first and
    # only then does the score decide: a collapsed restart has a spuriously low
    # S', so selecting on the score alone would prefer it.
    best = (float("inf"), 0.0)
    best_key = None
    for run in range(runs):
        common = dict(
            max_iter=params["max_iter"],
            tol=params["tol"],
            rng=seed + run,
            verbose=0,
        )
        # The class the guided runner instantiates, so tuning and evaluation
        # differ only in the seed.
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

        # Score, and how far this rounding fell into the collapse.
        candidate = hc.score_and_violation(A, P, metric=metric)
        key = (1 if candidate[1] > 0.0 else 0, candidate[0])
        if best_key is None or key < best_key:
            best, best_key = candidate, key

    return best


def _evaluate_hybrid(A, params, metric, seed):
    """The guided-bandit arm on one graph, at the plain arm's own spend."""
    n = A.shape[0]
    b = iter_budget(n)
    runs = int(params["runs"])
    P, _ = hybrid_qsa(
        A,
        c=params["c"],
        # Per-restart cap, derived from the ceiling rather than searched, and
        # unlike the plain arm's `MAX_ITER` it binds: it stops the first pull
        # from spending the whole budget.
        max_iter=b // runs,
        tol=params["tol"],
        runs=runs,
        init_method=params["init_method"],
        centrality_type=params["centrality_type"],
        division_constant=params["centrality_division_constant"],
        weights=params["weights"],
        arms=params["arms"],
        policy=params["policy"],
        r0_frac=params.get("r0_frac", 0.5),
        ucb_c=params.get("ucb_c", 1.0),
        budget=runs * (b // runs),
        # The binding one: iterations spent, not offered.
        iter_budget=b,
        seed=seed,
    )
    return hc.score_and_violation(A, P, metric=metric)


def _hybrid_params(trial):
    """The hybrid's own space: how to split the spend, and what to choose among.

    Three groups: the split (`runs`), the arm definitions, and one policy
    hyperparameter. The total spend is absent by construction.

    The arms differ along QSA's two guidance axes: `centrality_weight` and
    `centrality_division_constant`. `guide_lo`/`guide_hi` search the first at a
    shared matrix; `peaked` holds the weight at `guide_hi` and sharpens the
    matrix instead. `plain` is `centrality_weight = 0`, the unguided solver, and
    is listed first because ties go to the lowest index.

    `init_method` offers only the stochastic inits: barycenter is deterministic,
    so every pull of an arm would return the identical answer and `hybrid_qsa`
    refuses it. `centrality_type` is pinned to `"mixture"` because `hybrid_qsa`
    refuses a matrix that changes per pull, and a mixture at a simplex vertex is
    single-centrality guidance.
    """
    runs = trial.suggest_categorical("runs", list(HYBRID_RUNS))
    b = iter_budget(0)
    if b % runs:
        raise SystemExit(
            f"iteration ceiling {b} is not divisible by runs={runs}; adjust "
            "HYBRID_RUNS or ITER_PER_RESTART rather than letting a trial run "
            "short")

    c_min = float(os.environ.get("SYM_QSA_C_MIN", 1.0))
    c_max = float(os.environ.get("SYM_QSA_C_MAX", 30.0))

    # Ordered by construction, so TPE never spends trials on the half of the
    # space where the two guided arms are swapped and therefore identical.
    w_lo = trial.suggest_float("w_lo", 0.01, 0.5, log=True)
    w_hi = w_lo * trial.suggest_float("w_ratio", 2.0, 100.0, log=True)
    peak_scale = trial.suggest_float("peak_scale", 0.02, 0.5, log=True)

    policy = trial.suggest_categorical("policy", ["racing", "ucb1"])
    params = {
        "c": trial.suggest_float("c", c_min, c_max, log=c_min < 1.0),
        "tol": trial.suggest_float("tol", 1e-10, 1e-4, log=True),
        "init_method": trial.suggest_categorical(
            "init_method", list(STOCHASTIC_INITS)),
        "runs": runs,
        "n_runs": runs,
        "max_iter": b // runs,
        "policy": policy,
        "arms": (
            ("plain", 0.0, 1.0),
            ("guide_lo", w_lo, 1.0),
            ("guide_hi", w_hi, 1.0),
            ("peaked", w_hi, peak_scale),
        ),
        "centrality_division_constant": trial.suggest_float(
            "centrality_division_constant", 1e-3, 1.0, log=True),
        "centrality_type": "mixture",
        "weights": {c: trial.suggest_float(f"w_{c}", 0.0, 1.0)
                    for c in CENTRALITIES},
        # Recorded so best_params.pkl is self-describing; the runner reads them.
        "iter_per_restart": ITER_PER_RESTART,
        "plain_runs": HYBRID_SPEND_RUNS,
    }
    if policy == "racing":
        params["r0_frac"] = trial.suggest_float("r0_frac", 0.2, 0.8)
    else:
        params["ucb_c"] = trial.suggest_float("ucb_c", 0.1, 2.0, log=True)
    return params


def objective(trial):
    """Objective function for hyperparameter optimization."""
    if VARIANT == "hybrid":
        return _run_batches(trial, _hybrid_params(trial))
    # `c` is the diagonal penalty added to the Frank-Wolfe gradient
    # (grad = -2 A P A + diag(c)), so it discourages P from placing mass on the
    # diagonal, i.e. from fixing points. The default bound [1, 30] is overridable
    # so the floor can be pushed toward the c -> 0 limit; below 1 the variation
    # is in orders of magnitude, so the scale switches to logarithmic.
    c_min = float(os.environ.get("SYM_QSA_C_MIN", 1.0))
    c_max = float(os.environ.get("SYM_QSA_C_MAX", 30.0))
    params = {
        "c": trial.suggest_float("c", c_min, c_max, log=c_min < 1.0),
        "init_method": trial.suggest_categorical(
            "init_method",
            ["barycenter", "random_permutation", "random_doubly_stochastic"],
        ),
        # Frank-Wolfe stops when the relative change falls below `tol`, so this
        # is QSA's convergence axis -- the analogue of an iteration budget.
        "tol": trial.suggest_float("tol", 1e-10, 1e-4, log=True),
        "max_iter": MAX_ITER,
        "n_runs": RUNS,
    }
    if GUIDED:
        params.update(guidance_space(trial))
    return _run_batches(trial, params)


def _run_batches(trial, params):
    """Evaluate one configuration over the stratified batches, with pruning.

    Shared by all three arms, which differ only in what `evaluate_graph` does
    with `params`.
    """
    # Everything the runner needs, budget included.
    trial.set_user_attr("resolved_params", params)

    # One stratified batch at a time, each evaluated across GRAPH_WORKERS
    # processes. Pruning is checked between batches, so a hopeless configuration
    # dies early but on a balanced sample of every graph family.
    res = []
    # The graphs behind `res`, in the same order, so the trial value can weight
    # them; a pruned trial has seen only a prefix of BATCHES.
    seen = []
    for step, batch in enumerate(BATCHES, start=1):
        tasks = [(A, params, METRIC, SEED) for A in batch]
        res.extend(hc.map_graphs(evaluate_graph, tasks, GRAPH_WORKERS))
        seen.extend(batch)

        value, constraint, cstats = hc.fold_results(res, seen, WEIGHTING, FEASIBILITY)
        # Every batch, so a pruned trial still reports whether it was collapsing.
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
    if VARIANT == "hybrid":
        # The spend, not the per-restart cap, is what is held fixed here.
        print(f"  spend     : {iter_budget(0)} FW iterations = {HYBRID_SPEND_RUNS} x "
              f"{ITER_PER_RESTART}, split over runs in {list(HYBRID_RUNS)}")
        print(f"  arms      : plain, guide_lo, guide_hi, peaked; "
              f"policies {list(POLICIES)}; inits {list(STOCHASTIC_INITS)}")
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

    # cfg.trials is a total, not an increment: this may be a continuation
    # resubmission into an existing journal.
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
