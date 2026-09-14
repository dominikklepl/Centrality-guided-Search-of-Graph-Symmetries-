import os
import sys

import pickle

import numpy as np
import optuna

# Define project root relative to this script's location
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.basin.opt import BASIN, multi_restart  # noqa: E402
from src.basin.hybrid import POLICIES, hybrid_basin  # noqa: E402
from src.tabu.tabu_centrality import CENTRALITIES  # noqa: E402
from src.utils.objective import guidance_matrices  # noqa: E402

import hyperopt_common as hc  # noqa: E402
from hyperopt_population import guidance_space  # noqa: E402

# SYM_BASIN_VARIANT=basin (default) plain BASIN -> hyperparameters/basin_hyperopt/
# SYM_BASIN_VARIANT=sgbasin          guided arm  -> hyperparameters/basin_centrality_hyperopt/
# SYM_BASIN_VARIANT=hybrid           SGBASIN-A   -> hyperparameters/basin_hybrid_hyperopt/
VARIANT = os.environ.get("SYM_BASIN_VARIANT", "basin").lower()
if VARIANT not in ("basin", "sgbasin", "hybrid"):
    raise SystemExit(
        f"SYM_BASIN_VARIANT must be 'basin', 'sgbasin' or 'hybrid', got "
        f"{VARIANT!r}")
METHOD = {"basin": "basin", "sgbasin": "basin_centrality",
          "hybrid": "basin_hybrid"}[VARIANT]

# Set from the CLI in __main__; module level so objective() can read them.
METRIC = "sprime"
DATA_DIR = "data/training/"

# Shared so every search enumerates the training graphs in the same order.
get_all_files = hc.get_all_files


# Number of trials to run
N_TRIALS = 500
SEED = 42
# The descent budget, shared by tuning and evaluation. The learning rate couples
# with the iteration count, so the two stages must use the same value;
# run_basin.py reads it from the pickle for that reason.
MAX_ITER = int(os.environ.get("SYM_BASIN_MAX_ITER", 4000))
# Independent restarts inside one evaluation, best-of-RUNS on S'. Matches the
# annealing, tabu, population and QSA families. Persisted into the pickle and
# read by run_basin.py.
RUNS = 4

#: Gradient steps one plain-BASIN restart actually spends, measured flat in `n`
#: (27-31 steps/node at n=50 against 16 at n=100), so this is a per-restart
#: constant. BASIN stops on `early_stopping_patience` well short of `MAX_ITER`,
#: so `runs * max_iter` bounds nothing; the hybrid's ceiling is
#: `RUNS * STEPS_PER_RESTART` steps actually spent, enforced in `hybrid_basin`
#: via `iter_budget`.
STEPS_PER_RESTART = int(os.environ.get("SYM_BASIN_STEPS_PER_RESTART", 2000))


def iter_budget(n):
    """The hybrid's ceiling on gradient steps. `n` is accepted and ignored."""
    return RUNS * STEPS_PER_RESTART


#: How the ceiling may be split. Four arms make `runs=4` one pull each and no
#: pull left to exploit with, so 8 is the floor, as in `hyperopt_tabu.py`; every
#: value divides `iter_budget()` exactly.
HYBRID_RUNS = (8, 10, 16, 20, 25, 32, 40, 50)

# umbriel has no GPU nodes (pbsnodes reports ngpus 0/0), so this is opt-in via
# the environment rather than hard-coded on.
USE_GPU = os.environ.get("BASIN_USE_GPU", "0") == "1"

# Set in __main__ from the CLI: the stratified graph batches and the size of
# the pool that evaluates one batch.
BATCHES = []
GRAPH_WORKERS = 1
# Aggregation convention for the per-graph objective values; see hc.graph_weight.
WEIGHTING = "graph"
# How the fixed-point collapse is kept out of the search; overwritten from the
# CLI in __main__. See hyperopt_common.fold_results.
FEASIBILITY = "constraint"


def evaluate_graph(A, params, metric, max_iter, seed, use_gpu):
    """One graph, one configuration -- the unit of work handed to a worker.

    Every input is an argument rather than a module global, so the function
    behaves identically under ``fork``, ``spawn`` and ``forkserver``.
    """
    hybrid = "policy" in params
    if hybrid:
        # Per-restart cap derived from the ceiling; unlike the plain arm's
        # MAX_ITER this one binds.
        max_iter = iter_budget(A.shape[0]) // int(params["runs"])

    optimiser = BASIN(
        A=A,
        m=params["m"],
        gamma=params["gamma"],
        learning_rate=params["learning_rate"],
        fixed_point_penalty_weight=params["fixed_point_penalty_weight"],
        beta=params["beta"],
        scheduler_factor=params["scheduler_factor"],
        scheduler_patience=params["scheduler_patience"],
        lambda_l2=params["lambda_l2"],
        lambda_ortho=params["lambda_ortho"],
        ortho_form=params.get("ortho_form", "column"),
        init_method=params["init_method"],
        max_iter=max_iter,
        centrality_loss_weight=params.get("centrality_weight", 0.0),
        use_GPU=use_gpu,
        seed=seed,
    )

    if hybrid:
        n = A.shape[0]
        b = iter_budget(n)
        runs = int(params["runs"])
        P, _, _ = hybrid_basin(
            optimiser,
            A=A,
            runs=runs,
            centrality_type=params["centrality_type"],
            division_constant=params["centrality_division_constant"],
            weights=params["weights"],
            arms=params["arms"],
            policy=params["policy"],
            r0_frac=params.get("r0_frac", 0.5),
            ucb_c=params.get("ucb_c", 1.0),
            budget=runs * max_iter,
            iter_budget=b,
            seed=seed,
        )
        return hc.score_and_violation(A, P, metric=metric)

    restarts = int(params.get("n_runs", 1))
    # The plain arm passes no matrix; the guided arm converts the shared
    # unit-mean schedule to torch.
    matrices = None
    if params.get("centrality_weight", 0.0) > 0.0:
        import torch

        matrices = [
            torch.tensor(M, dtype=torch.float32)
            for M in guidance_matrices(
                A,
                params["centrality_type"],
                restarts,
                params.get("weights"),
                params.get("centrality_division_constant", 1.0),
            )
        ]

    P, _, _ = multi_restart(
        optimizer=optimiser,
        num_restarts=restarts,
        centrality_matrix=matrices,
        seed=seed,
        verbose=False,
    )

    # Rescored here so the objective stays selectable (S vs S') and the collapse
    # violation comes out alongside it.
    return hc.score_and_violation(A, P, metric=metric)


def _hybrid_params(trial):
    """The hybrid's own space: how to split the spend, and what to choose among.

    Added on top of BASIN's base configuration: every arm holds the trial's
    configuration fixed and differs only in the guidance. Three groups: the
    split (`runs`), the arm definitions along `centrality_loss_weight` and
    `centrality_division_constant`, and one policy hyperparameter. The total
    spend is absent by construction.

    `centrality_type` is pinned to "mixture" because `hybrid_basin` refuses
    "all", which would vary the matrix per pull and give the selector a second
    axis it cannot separate from the arm.
    """
    runs = trial.suggest_categorical("runs", list(HYBRID_RUNS))
    b = iter_budget(0)
    if b % runs:
        raise SystemExit(
            f"step ceiling {b} is not divisible by runs={runs}; adjust "
            "HYBRID_RUNS or STEPS_PER_RESTART rather than letting a trial run "
            "short")

    # Ordered by construction, so the two guided arms are never swapped.
    w_lo = trial.suggest_float("w_lo", 0.01, 0.5, log=True)
    w_hi = w_lo * trial.suggest_float("w_ratio", 2.0, 100.0, log=True)
    peak_scale = trial.suggest_float("peak_scale", 0.02, 0.5, log=True)

    policy = trial.suggest_categorical("policy", ["racing", "ucb1"])
    params = {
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
        "steps_per_restart": STEPS_PER_RESTART,
        "plain_runs": RUNS,
    }
    if policy == "racing":
        params["r0_frac"] = trial.suggest_float("r0_frac", 0.2, 0.8)
    else:
        params["ucb_c"] = trial.suggest_float("ucb_c", 0.1, 2.0, log=True)
    return params


def objective(trial):
    # Each regularisation term keeps its own on/off boolean. Searching the
    # weights unconditionally with a 1e-6 log floor is not equivalent, because
    # `lambda_ortho > 0` also decides whether the O(n m^2) Gram is *computed*:
    # at m ~ 4910, n = 100 that term costs 1.03 s per iteration against 0.017 s
    # for the rest of the step, so an always-on penalty would make the search
    # select on runtime rather than on quality.
    #
    # The conditional space drops the gated parameters from `study.best_params`;
    # `resolved_params` below carries the full configuration instead.
    #
    # `m_is_ratio` is structural rather than an on/off switch: a float `m` makes
    # BASIN set m = round(ratio * n) (see `init_with_adjacency`), so the
    # embedding dimension scales with the graph, whereas an int pins one
    # absolute dimension across all sizes.
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True),
        "init_method": trial.suggest_categorical(
            "init_method", ["random", "barycenter"]
        ),
        "fixed_point_penalty_weight": trial.suggest_float(
            "fixed_point_penalty_weight", 0.01, 10.
        ),
        "beta": trial.suggest_float("beta", 1.0, 200.0),
    }

    # SYM_BASIN_M_FORM pins the parametrisation instead of searching it, so the
    # forms can be compared on equal terms; pinning removes the categorical from
    # the space rather than fixing its value, which keeps the sampler from
    # modelling a constant. "n" is not a third branch of the same search: it
    # takes `m` out of the space and sets it structurally. P_hat = S T^T with
    # S, T in R^(n x m) is rank-limited only while m < n, so capacity stops
    # binding at exactly m = n.
    m_form = os.environ.get("SYM_BASIN_M_FORM", "int")
    if m_form not in ("both", "ratio", "int", "n"):
        raise ValueError(
            f"SYM_BASIN_M_FORM must be 'both', 'ratio', 'int' or 'n', got {m_form!r}"
        )
    if m_form == "n":
        # A float reaches BASIN as a ratio of n (`init_with_adjacency`), so 1.0
        # is m = n at every size. Set, never suggested.
        params["m_is_ratio"] = True
        params["m"] = 1.0
    elif m_form == "both":
        params["m_is_ratio"] = trial.suggest_categorical("m_is_ratio", [True, False])
    else:
        params["m_is_ratio"] = m_form == "ratio"

    if m_form != "n":
        # Both bounds are overridable. The ratio floor is 0.05 (m = 5 at
        # n = 100): at a floor of 1.0 the ratio form can only express m >= n, so
        # S and T carry 2*n*m >= 2n^2 parameters against n^2 for the dense
        # doubly-stochastic relaxation BASIN is meant to factorise, i.e. the
        # low-rank regime was outside the search space. Log-sampled because the
        # range spans three orders of magnitude. The integer floor is 100: below
        # the largest n in the corpus the integer form expresses the ratio
        # form's low-rank regime, which has its own branch and bounds.
        ratio_min = float(os.environ.get("SYM_BASIN_M_RATIO_MIN", 0.05))
        ratio_max = float(os.environ.get("SYM_BASIN_M_RATIO_MAX", 60.0))
        int_max = int(os.environ.get("SYM_BASIN_M_INT_MAX", 5000))
        int_min = int(os.environ.get("SYM_BASIN_M_INT_MIN", 100))
        if params["m_is_ratio"]:
            # float -> BASIN reads it as a ratio of n
            params["m"] = trial.suggest_float("m_float", ratio_min, ratio_max, log=True)
        else:
            params["m"] = trial.suggest_int("m_int", int_min, int_max, log=True)

    # deviation from double stochasticity
    if trial.suggest_categorical("constrain_dstoch", [True, False]):
        params["gamma"] = trial.suggest_float("gamma", 1e-6, 1.0, log=True)
    else:
        params["gamma"] = 0.0

    # L2 norm of the learnable embeddings
    if trial.suggest_categorical("constrain_l2", [True, False]):
        params["lambda_l2"] = trial.suggest_float("lambda_l2", 1e-6, 1.0, log=True)
    else:
        params["lambda_l2"] = 0.0

    # Orthogonality of the learnable embeddings. Only "auto" is searched: it
    # penalises ||S S^T - I_n|| whenever m > n, where ||S^T S - I_m|| is
    # unsatisfiable (an n x m matrix has rank <= n) and costs O(n m^2) instead
    # of O(n^2 m). "column" survives only as the constructor default, so older
    # pickles that predate the key still replay exactly.
    if trial.suggest_categorical("constrain_ortho", [True, False]):
        params["lambda_ortho"] = trial.suggest_float(
            "lambda_ortho", 1e-6, 1.0, log=True
        )
        params["ortho_form"] = "auto"
    else:
        params["lambda_ortho"] = 0.0
        params["ortho_form"] = "column"

    if trial.suggest_categorical("use_scheduler", [True, False]):
        params["scheduler_factor"] = trial.suggest_float(
            "scheduler_factor", 0.5, 0.999
        )
        params["scheduler_patience"] = trial.suggest_int("scheduler_patience", 1, 20)
    else:
        # BASIN treats scheduler_factor=None as "no scheduler"; patience is then
        # unused but still recorded so the configuration stays complete.
        params["scheduler_factor"] = None
        params["scheduler_patience"] = 10

    # The complete configuration, gates already applied. save_best pickles this
    # instead of study.best_params, which drops whatever the trial never
    # sampled. The budget travels with it, so the runner cannot evaluate at one
    # the search did not select under.
    if VARIANT == "sgbasin":
        # `centrality_weight` maps onto BASIN's `centrality_loss_weight`, which
        # is dimensionless because the loss divides the reward by n.
        params.update(guidance_space(trial))

    params["max_iter"] = MAX_ITER
    params["n_runs"] = RUNS
    if VARIANT == "hybrid":
        params.update(_hybrid_params(trial))
    trial.set_user_attr("resolved_params", params)

    # One stratified batch at a time, each across GRAPH_WORKERS processes.
    # Pruning is checked between batches, on a balanced sample of every family.
    res = []
    # The graphs behind `res`, in order, so the value can weight them; a pruned
    # trial has seen only a prefix of BATCHES.
    seen = []
    for step, batch in enumerate(BATCHES, start=1):
        tasks = [(A, params, METRIC, MAX_ITER, SEED, USE_GPU) for A in batch]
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
        print(f"  spend     : {iter_budget(0)} steps = {RUNS} x "
              f"{STEPS_PER_RESTART}, split over runs in {list(HYBRID_RUNS)}")
        print(f"  arms      : plain, guide_lo, guide_hi, peaked; "
              f"policies {list(POLICIES)}")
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

    hc.save_best(cfg, study, notes="umbriel has no GPU nodes, so use_GPU is taken from the BASIN_USE_GPU environment variable (default off).")
    print("Optimization complete!")
