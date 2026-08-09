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
# Imported rather than re-declared so every guided arm searches identical
# guidance bounds; a second copy of these lines is how two arms drift.
from hyperopt_population import guidance_space  # noqa: E402

# SYM_BASIN_VARIANT=basin (default) plain BASIN  -> hyperparameters/basin_hyperopt/
# SYM_BASIN_VARIANT=sgbasin          guided arm  -> hyperparameters/basin_centrality_hyperopt/
#
# Both arms share this script, as the tabu and QSA arms share theirs, so the two
# cannot drift in anything but the guidance. The guided arm runs alongside the
# plain search rather than after it: the interesting quantity is whether SGBASIN
# catches or overtakes BASIN's trajectory, and that is only visible if both are
# spending trials at the same time. `scripts/basin_guidance_ab.py` answers a
# narrower question -- does guidance move BASIN at a fixed configuration -- and
# is not a substitute for a search.
#
# SYM_BASIN_VARIANT=hybrid           SGBASIN-A   -> hyperparameters/basin_hybrid_hyperopt/
VARIANT = os.environ.get("SYM_BASIN_VARIANT", "basin").lower()
if VARIANT not in ("basin", "sgbasin", "hybrid"):
    raise SystemExit(
        f"SYM_BASIN_VARIANT must be 'basin', 'sgbasin' or 'hybrid', got "
        f"{VARIANT!r}")
METHOD = {"basin": "basin", "sgbasin": "basin_centrality",
          "hybrid": "basin_hybrid"}[VARIANT]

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
# The descent budget, shared by tuning and evaluation. The value must be
# identical in both -- the learning rate couples with the iteration count, so a
# mismatch silently evaluates a configuration at a budget it was not selected
# under. run_basin.py reads it from the pickle for that reason.
#
# History: 1000 in the V1 search against 2000 in V1 production (a real
# mismatch); raised to 40000 for V2 so the cap never binds and BASIN stops on
# its own `early_stopping_patience` (verified by the budget sweep of
# 2026-08-01, which also showed patience 50 is enough -- n=20 and n=50 flat
# from 25, n=100 gaining 2.2% from 25 to 800 at 2.5x the time).
#
# Lowered to 10000 on 2026-08-04, Dominik's call, to buy search throughput on
# the re-tune against the connectivity-filtered training set. Known cost, since
# it is a real cap and not a free one: the killed search's best trials sat in
# the small-learning-rate regime (basin_centrality trial 70 at lr=1.2e-5 ran 57
# min; lr<1e-4 averaged 23.8 min and S'=0.094 against 1.1 min and S'=0.126 for
# lr>=1e-3), and those are exactly the trials 10000 truncates. TPE will
# therefore be steered toward faster-converging configurations. The cap is
# uniform across arms and travels into evaluation, so the comparison stays
# internally consistent -- it is a smaller compute allowance for BASIN, not a
# biased one.
#
# Lowered again to 4000 on 2026-08-09, for the generator-v7 restart: the whole
# tuning corpus is being re-searched from scratch and BASIN is the long pole.
# It remains twice V1's *deployed* 2000 and, unlike V1, is the same number in
# the search and at evaluation, so the V1 mismatch does not come back. The
# steering cost noted above applies a fortiori and is the accepted price.
MAX_ITER = int(os.environ.get("SYM_BASIN_MAX_ITER", 4000))
# Independent restarts inside one evaluation, best-of-``RUNS`` on S'. 4, matching
# the annealing, tabu, population and QSA families: the inner restart count is
# compute handed to a method, and BASIN's was 1 in both tuning and evaluation --
# self-consistent, but a quarter of what SA was given. Persisted into the pickle
# and read by run_basin.py.
RUNS = 4

#: Gradient steps one plain-BASIN restart actually spends. Measured 2026-08-06
#: on four training graphs, two restarts each, at the adopted (V1) configuration
#: with the cap at 40000: 1286, 1456, 1431, 1657, 1582, 1659, 1840 steps, plus
#: one restart that ran to the cap. Roughly **flat in n** -- 27-31 steps/node at
#: n=50 against 16 at n=100 -- so this is a per-restart constant, not a per-node
#: one; a per-node ceiling would hand the hybrid more compute at n=100 than the
#: plain arm spends there.
#:
#: Its purpose is the one `SPEND_PER_NODE` serves in
#: `scripts/hyperopt_sa_centrality.py`: BASIN stops on
#: `early_stopping_patience`, well short of `MAX_ITER`, so `runs * max_iter`
#: bounds nothing and a bandit given more restarts would simply be given more
#: descent. The ceiling is `RUNS * STEPS_PER_RESTART` steps actually spent,
#: enforced inside `hybrid_basin` via `iter_budget`.
#:
#: 2000 is just above the measured band. The restart that hit the cap is *not*
#: funded by it, which is deliberate and conservative: on a graph where plain
#: BASIN descends for 40000 steps the hybrid gets 8000, so the arm is
#: underfunded rather than over.
STEPS_PER_RESTART = int(os.environ.get("SYM_BASIN_STEPS_PER_RESTART", 2000))


def iter_budget(n):
    """The hybrid's hard ceiling on gradient steps.

    `n` is accepted and ignored -- the measured spend is flat in it -- so this
    reads like the annealing call site and the difference is documented rather
    than silent.
    """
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

    Pure by construction: every input is an argument rather than a module
    global, so the function behaves identically under ``fork``, ``spawn`` and
    ``forkserver``, and calling it in-process is a valid reference for the
    parallel path.
    """
    hybrid = "policy" in params
    if hybrid:
        # The split is the hybrid's question, the total is not its to choose, so
        # the per-restart cap is derived from the ceiling. Unlike the plain arm's
        # MAX_ITER this cap does bind -- it is what stops the first pull from
        # spending the whole budget.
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
        # MAX_ITER, the same value run_basin.py reads from the pickle. The V1
        # search used 1000 while production ran 2000, so the tuned configuration
        # was selected under half the descent budget it was deployed with.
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
            # The binding one: steps *spent*. See STEPS_PER_RESTART.
            iter_budget=b,
            seed=seed,
        )
        return hc.score_and_violation(A, P, metric=metric)

    restarts = int(params.get("n_runs", 1))
    # The plain arm passes no matrix at all, so it stays byte-identical to the
    # search that is already running; the guided arm takes the shared schedule,
    # already unit-mean, and only converts it to torch.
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

    # multi_restart already returns S, but rescoring here keeps the objective
    # selectable (S vs S') and yields the collapse violation alongside it. The
    # value is the honest metric even for a collapsed solution; keeping the
    # collapse out of the search is the constraint's job.
    return hc.score_and_violation(A, P, metric=metric)


def _hybrid_params(trial):
    """The hybrid's own space: how to split the spend, and what to choose among.

    Added *on top of* BASIN's base configuration rather than replacing it: the
    embedding dimension, learning rate and penalties are not guidance, and racing
    over them would be per-instance hyperparameter search at evaluation time --
    a much stronger claim than this paper makes, and one no equal-budget
    comparison against a tuned static arm would support. Every arm here holds the
    trial's configuration fixed and differs only in the guidance.

    Three groups, as in `scripts/hyperopt_tabu.py`: the split (`runs`), the arm
    definitions along BASIN's two guidance axes -- `centrality_loss_weight` for
    strength and `centrality_division_constant` for the peakedness of the
    similarity matrix -- and one policy hyperparameter. The total spend is absent
    by construction; it is the dimension along which this arm could otherwise buy
    compute.

    `centrality_type` is pinned to `"mixture"` because `hybrid_basin` refuses
    `"all"`, which would vary the matrix per pull and give the selector a second
    axis it cannot separate from the arm. A mixture at a simplex vertex is
    single-centrality guidance, so nothing is lost.
    """
    runs = trial.suggest_categorical("runs", list(HYBRID_RUNS))
    b = iter_budget(0)
    if b % runs:
        raise SystemExit(
            f"step ceiling {b} is not divisible by runs={runs}; adjust "
            "HYBRID_RUNS or STEPS_PER_RESTART rather than letting a trial run "
            "short")

    # Ordered by construction, so TPE never spends trials on the half of the
    # space where the two guided arms are swapped and therefore identical.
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
    # Each regularisation term keeps its own on/off boolean, as in V1. Searching
    # the weights unconditionally with a 1e-6 log floor looks equivalent -- the
    # term contributes nothing numerically -- but it is not, because `lambda_ortho
    # > 0` also decides whether the O(n m^2) Gram is *computed*. At m = 4910,
    # n = 100 that term costs 1.03 s per iteration against 0.017 s for the whole
    # rest of the step, so an always-on penalty makes a large-m trial ~60x more
    # expensive than a small-m one and the search selects on runtime rather than
    # on quality. The booleans restore the V1 cost structure and, for
    # `constrain_ortho`, encode a real structural choice rather than a nuisance.
    #
    # The conditional space has one known failure mode: `study.best_params` omits
    # the gated parameters, which is why the V1 pickle carries no `lambda_ortho`
    # and no scheduler settings. `resolved_params` below closes that hole -- the
    # full configuration, gates already applied, is what `save_best` pickles.
    #
    # `m_is_ratio` is the one categorical kept for a different reason: it is not an
    # on/off switch
    # for a penalty but a structural choice: a float `m` makes BASIN set
    # m = round(ratio * n) (see `init_with_adjacency`), so the embedding dimension
    # scales with the graph, whereas an int pins one absolute dimension across all
    # sizes. V1 pinned it to `[False]` and never explored the scaling variant,
    # which is how the tuned configuration ended up with m = 4910 at n = 20 as
    # well as at n = 100.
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
    # two forms can be compared on equal terms. Left free ("both"), TPE spends
    # its budget where the size-weighted mean is lowest -- 45 integer trials
    # against 12 ratio ones in the first serial search -- and the ratio branch is
    # never paired with a working gamma, so its 12% deficit there confounds the
    # parametrisation with the other penalties. Pinning it removes the categorical
    # from the space entirely rather than fixing its value, which keeps the
    # sampler from modelling a constant.
    m_form = os.environ.get("SYM_BASIN_M_FORM", "both")
    if m_form not in ("both", "ratio", "int"):
        raise ValueError(
            f"SYM_BASIN_M_FORM must be 'both', 'ratio' or 'int', got {m_form!r}"
        )
    if m_form == "both":
        params["m_is_ratio"] = trial.suggest_categorical("m_is_ratio", [True, False])
    else:
        params["m_is_ratio"] = m_form == "ratio"

    # Both ceilings are overridable because the first pinned pair of searches ran
    # into them: the ratio search settled at m = 49.91 n against a ceiling of 50,
    # pressed flat against the bound, so its optimum was truncated rather than
    # found. A bound the optimum sits on is not a result. The ceiling is 60 from
    # 2026-08-02 for the same reason -- it gives the optimum somewhere to go.
    #
    # The floor moved from 1.0 to 0.05 on the same date, and matters more. At a
    # floor of 1.0 the ratio form can only express m >= n, so S and T carry
    # 2*n*m >= 2n^2 parameters against n^2 for the dense doubly-stochastic
    # relaxation BASIN is meant to factorise: the low-rank regime was outside the
    # search space entirely, and no scalability claim (R4.4) could be made from a
    # parametrisation that is strictly larger than the thing it replaces. 0.05
    # reaches m = 5 at n = 100.
    #
    # Sampled on a log scale because the range now spans three orders of
    # magnitude. Linear sampling would put ~1.6% of the mass below m = n and
    # spend the rest re-confirming the over-parametrised regime already known to
    # score 0.1108.
    ratio_min = float(os.environ.get("SYM_BASIN_M_RATIO_MIN", 0.05))
    ratio_max = float(os.environ.get("SYM_BASIN_M_RATIO_MAX", 60.0))
    int_max = int(os.environ.get("SYM_BASIN_M_INT_MAX", 5000))
    if params["m_is_ratio"]:
        # float -> BASIN reads it as a ratio of n
        params["m"] = trial.suggest_float("m_float", ratio_min, ratio_max, log=True)
    else:
        params["m"] = trial.suggest_int("m_int", 1, int_max)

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
    # penalises ||S S^T - I_n|| whenever m > n, where the submitted
    # ||S^T S - I_m|| is unsatisfiable (an n x m matrix has rank <= n) and costs
    # O(n m^2) instead of O(n^2 m). Measured at n = 100, m ~ 4000: "auto" matches
    # or beats "column" on S' while a whole trial takes 6-60 s against >10 min.
    # "column" survives only as the constructor default, so V1 pickles -- which
    # predate the key and had constrain_ortho = False -- still replay exactly.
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
    # instead of study.best_params, which would drop whatever the winning trial
    # never sampled.
    # The budget travels with the configuration, so the runner cannot evaluate
    # at one the search did not select under.
    if VARIANT == "sgbasin":
        # The same space every other guided arm searches: a weight, the shape of
        # the similarity matrix, and the blend mode as a conditional parameter.
        # `centrality_weight` maps onto BASIN's `centrality_loss_weight`, which is
        # dimensionless because the loss divides the reward by n.
        params.update(guidance_space(trial))

    params["max_iter"] = MAX_ITER
    params["n_runs"] = RUNS
    if VARIANT == "hybrid":
        params.update(_hybrid_params(trial))
    trial.set_user_attr("resolved_params", params)

    # One stratified batch at a time, each batch evaluated across GRAPH_WORKERS
    # processes. Pruning is checked between batches, so a hopeless configuration
    # still dies early -- but on a balanced sample of every graph family rather
    # than on whichever family happens to come first in the enumeration.
    res = []
    # The graphs behind `res`, in the same order, so the trial value can weight
    # them. Kept explicitly rather than re-deriving from BATCHES because a
    # pruned trial has seen only a prefix of the batches.
    seen = []
    for step, batch in enumerate(BATCHES, start=1):
        tasks = [(A, params, METRIC, MAX_ITER, SEED, USE_GPU) for A in batch]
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
    if VARIANT == "hybrid":
        # The spend, not the per-restart cap, is what is held fixed here.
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
