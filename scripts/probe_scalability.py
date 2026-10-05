#!/usr/bin/env python3
"""Feasibility probe for large graphs.

Measures, per method, whether an n >= 200 run finishes, exhausts a wall-clock
budget, or exhausts memory. One process per (method, graph), one restart, one
run, a hard timeout and a peak-RSS reading, all recorded whether the task
succeeded or not.

Two things this does not do:

1. It does not re-tune. Every method runs on the parameters in
   `hyperparameters/{method}_hyperopt/best_params.pkl`, tuned at n <= 100, which
   is what a large-n experiment would use.
2. It does not compare quality across methods. One restart at a possibly
   truncated budget is not a score; the `sprime` column is a sanity check.

Usage:

    # default: 1 graph per (type, size, density), n in {200, 500, 1000}
    python scripts/probe_scalability.py --out results/scalability_probe.csv

    # more graphs per cell
    python scripts/probe_scalability.py --per-type 5 --sizes 200,500

    # one method, useful when chasing a single failure
    python scripts/probe_scalability.py --methods basin --timeout 900
"""

import argparse
import atexit
import csv
import json
import os
import pickle
import resource
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

# Live child process groups, so the parent can take them down with it.
#
# Each child is started with `start_new_session=True` (see `_run_task`), which the
# per-method timeout needs: one `killpg` then removes the child and whatever
# workers torch or the GA left behind. But a new session is outside the job's
# session, so PBS's `qdel` reaps this parent and leaves every child running at
# full CPU with the node reported free. Hence the explicit cleanup below. The set
# is guarded because `_run_task` runs on a ThreadPoolExecutor.
_LIVE_PGIDS = set()
_LIVE_LOCK = threading.Lock()


def _reap_children(signum=None, frame=None):
    """SIGKILL every live child process group, then re-raise fatal signals.

    Registered for SIGTERM and SIGINT and on normal exit. SIGKILL rather than
    SIGTERM because the point is to guarantee nothing survives the parent --
    a child that ignores or is slow to handle SIGTERM is exactly the failure
    mode being fixed, and the children hold no state worth flushing.
    """
    with _LIVE_LOCK:
        pgids = list(_LIVE_PGIDS)
        _LIVE_PGIDS.clear()
    for pgid in pgids:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if signum is not None:
        # Exit with the conventional 128+n so PBS records the signal rather
        # than a clean 0; the default handler is restored first so the exit
        # status is the real one.
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)


# Every worker is a separate process running one graph, so any BLAS-level
# threading inside it multiplies the load by an unknown factor and destroys the
# timing measurement this whole script exists to make. Pinned before numpy or
# torch is imported in the child (see `_child_env`).
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

DEFAULT_METHODS = [
    "random", "annealing", "annealing_centrality", "qsa", "basin",
    "tabu", "tabu_centrality", "pso", "pso_centrality",
    "de", "de_centrality", "ga", "ga_cg",
]

# Cores each method occupies while running. Everything is single-threaded
# except the GA, whose islands() opens a pool of SYM_GA_ISLANDS processes per
# call; scheduling it as if it were single-threaded would oversubscribe the node
# tenfold and corrupt every concurrent timing.
METHOD_CORES = {"ga": 10, "ga_cg": 10}

# Methods deferred to the end of the run whatever order they were requested in.
# The GA is both the slowest and the widest, so a GA task sitting in the pool
# holds ten cores the fourteen cheap methods could have used; running it last
# means the rest of the table is complete before the expensive arm starts.
METHOD_LAST = ("ga", "ga_cg")

# Per-method wall-clock caps, overriding --timeout. Only the GA has one: it is
# an order of magnitude slower than everything else here, so a global timeout
# generous enough for it would let a genuinely hung method burn the same.
METHOD_TIMEOUT = {"ga": 300, "ga_cg": 300}

# The single parameter that buys each method more search, and the *starting*
# value of the ramp that calibrates it.
#
# These are deliberately tiny. The ramp doubles from here until one rung costs
# a measurable slice of the budget, so the starting value only has to be small
# enough to finish quickly at the largest n -- a fixed calibration knob cannot
# do that, because per-iteration cost grows by two orders of magnitude between
# n=200 and n=2000 and any single value is either useless at the small end or
# fatal at the large one.
#
# Under --budget these override the tuned value, and nothing else does: every
# other parameter stays at what the n <= 100 search chose. That is the honest
# reading of a scaling experiment -- the budget is the one knob that cannot be
# transferred across an order of magnitude in n, because a fixed iteration
# count spends 25x less effort per node at n=1000 than at n=200, which is
# exactly how the earlier fixed-budget probe drove SA and BASIN to the random
# baseline. Every other transferred parameter remains a stated limitation.
#
# `random` is absent: it has no budget knob and is a one-shot baseline.
BUDGET_KNOB = {
    "annealing": 500, "annealing_centrality": 500,
    "qsa": 5, "qsa_centrality": 5,
    "basin": 20, "basin_centrality": 20,
    "tabu": 200, "tabu_centrality": 200, "tabu_hybrid": 200,
    "pso": 5, "pso_centrality": 5,
    "de": 5, "de_centrality": 5,
    "ga": 1, "ga_cg": 1,
}

# A ramp rung stops doubling once it costs this fraction of the budget; the
# whole ramp then costs about twice that, since the rungs are geometric.
RAMP_TARGET = 0.05

# Ceiling on the knob the fill rung may request, so a method whose calibration
# rung is dominated by fixed startup cost cannot extrapolate to an absurd value.
KNOB_MAX = 50_000_000


# --------------------------------------------------------------------------
# corpus
# --------------------------------------------------------------------------

def generate_corpus(sizes, densities, per_type, seed, outdir,
                    families=("BA", "ER", "LRM_ER_rewired"), rewiring=3,
                    rewirings=None, rew_mode="nodes"):
    """Write probe graphs in the same {index: adjacency} pickle layout as the
    test set, so the GA -- which takes a path and an index, not a matrix -- can
    be probed through the same interface as everything else.

    `rewiring` is a percentage of nodes, the same parameterisation
    `scripts/generate_training_data.py` uses (`k = int(rewiring/100 * n)`), and
    it appears in the filename so two rewiring levels never share a file.

    `rew_mode="edges"` switches the LRM to the adopted parameterisation
    (`k = max(1, round(rew/100 * m))`, `m` from the unrewired LRM at the same
    seed) by delegating to `scripts/generate_graphs.sample_connected`, the code
    path the reported splits are built from, which also brings the connectivity
    filter. The `split` string is distinct, so no probe graph can collide with a
    training or test seed. Use it with a distinct `--data-dir`: the two
    parameterisations write the same filenames.

    `rewirings` is the list of LRM levels to build; the non-LRM families ignore
    it and are built once. `rewiring` is the single-level spelling.
    """
    from src.data.graph_sampling import (
        sample_barabasi_albert,
        sample_erdos_renyi,
        sample_rewired_lateral_random_model,
    )
    import networkx as nx

    if rew_mode == "edges":
        from generate_graphs import sample_connected

    levels = [int(rewiring)] if rewirings is None else [int(r) for r in rewirings]

    files = []
    for gtype in families:
        d = os.path.join(outdir, gtype)
        os.makedirs(d, exist_ok=True)
        for n in sizes:
            for dens in densities:
              # Only the LRM has a rewiring axis; the others are built once and
              # carry rew = 0 so the column is never empty.
              for rew in (levels if gtype == "LRM_ER_rewired" else [0]):
                stem = f"{gtype}_nNodes{n}_density{int(dens * 100)}"
                if gtype == "LRM_ER_rewired":
                    stem += f"_rew{rew}"
                path = os.path.join(d, stem + ".p")
                if not os.path.exists(path):
                    graphs = {}
                    for i in range(per_type):
                        s = seed + i + n + int(dens * 1000)
                        if rew_mode == "edges":
                            g, _att = sample_connected(
                                "scalability_v7", gtype, n, dens, rew, i)
                        elif gtype == "BA":
                            g = sample_barabasi_albert(n, dens, seed=s)
                        elif gtype == "ER":
                            g = sample_erdos_renyi(n, dens, seed=s)
                        else:
                            g = sample_rewired_lateral_random_model(
                                n, dens, 0.15, int(rew / 100 * n),
                                base_type="ER", seed=s)
                        graphs[i] = nx.to_numpy_array(g)
                    with open(path, "wb") as f:
                        pickle.dump(graphs, f)
                    print(f"generated {path} ({per_type} graphs, n={n})", flush=True)
                with open(path, "rb") as f:
                    have = len(pickle.load(f))
                if have < per_type:
                    raise SystemExit(
                        f"{path} holds {have} graphs but --per-type is {per_type}; "
                        f"delete the file to regenerate at the larger size")
                for i in range(per_type):
                    files.append((path, i, gtype, n, dens, rew))
    return files


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def scores(A, perm):
    """S, S' and the fixed-point count of a permutation, from scratch.

    Recomputed here rather than trusted from each optimiser's own return value:
    the methods do not agree on which of the two normalisations they report, and
    a probe whose numbers are not comparable is worse than no probe.
    """
    n = A.shape[0]
    perm = np.asarray(perm, dtype=int)
    P = np.zeros((n, n))
    P[np.arange(n), perm] = 1
    d = float(np.linalg.norm(A - P @ A @ P.T, "fro") ** 2)
    F = int((perm == np.arange(n)).sum())
    denom = n * (n - 1) - F * (F - 1)
    return d / (n * (n - 1)), (d / denom if denom > 0 else float("inf")), F


def planted_halfswap(n):
    """The planted map of the LRM and the MMM, `sigma(i) = i + n/2 (mod n)`.

    An exact automorphism at LRM rew0 and MMM pert0 -- verified as S' = 0 on all
    200 rew0 test graphs -- and an approximate one past those rungs. A pure
    function of n, so nothing is stored alongside the graph.
    """
    return np.roll(np.arange(n), n // 2)


def planted_recovery(A, perm):
    """How close a returned permutation is to the planted half-swap.

    Two permutations with the same score can be entirely different maps, so the
    recovery is reported beside it:

    * `exact`      : the map *is* the half-swap;
    * `frac`       : share of nodes mapped as the half-swap maps them;
    * `cayley`     : Cayley distance `n - c(perm . sigma^-1)`, the minimum number
                     of transpositions between the two, normalised by n-1;
    * `sprime_ref` : S' of the half-swap itself on this graph, i.e. the score to
                     beat. Zero at rew0/pert0 by construction and positive past
                     them, so those rungs are a beat/tie/lose comparison rather
                     than an accuracy against a ground truth.
    """
    n = A.shape[0]
    sigma = planted_halfswap(n)
    perm = np.asarray(perm, dtype=int)
    frac = float((perm == sigma).mean())
    # sigma is an involution, so sigma^-1 == sigma.
    q = perm[sigma]
    seen = np.zeros(n, dtype=bool)
    cycles = 0
    for i in range(n):
        if not seen[i]:
            cycles += 1
            j = i
            while not seen[j]:
                seen[j] = True
                j = q[j]
    _s, sp_ref, _F = scores(A, sigma)
    return {"planted_exact": int(frac == 1.0),
            "planted_frac": frac,
            "planted_cayley": (n - cycles) / (n - 1),
            "planted_sprime": sp_ref}


# --------------------------------------------------------------------------
# adapters -- one per method, each returning a permutation vector
# --------------------------------------------------------------------------

# The parameter directory is not always the method name: the annealing runners
# load `sa` / `sa_centrality` (`run_annealing.py:31`). Getting this wrong is
# silent -- the pickle simply isn't there -- so the lookup is explicit and
# missing files raise instead of falling back to library defaults, which would
# have the probe time a configuration nobody runs.
PARAM_DIR = {"annealing": "sa", "annealing_centrality": "sa_centrality"}


def _knob(args, default):
    """The budget knob for this run: the calibrated value under --budget, else
    whatever the tuned configuration or the runner default supplies."""
    k = getattr(args, "knob", None)
    return int(k) if k else default


def _scaled_patience(args, p, budget_key):
    """The stagnation stop, rescaled in proportion to the budget knob.

    Left alone, a patience tuned against 200000 tabu iterations would stop a
    5-million-iteration run at the same absolute number of barren iterations,
    so the extra budget would be silently refused and the wall-clock comparison
    would measure nothing. Scaling keeps the stop meaning the same *fraction*
    of the budget it meant when it was tuned.
    """
    patience = p.get("patience")
    k = getattr(args, "knob", None)
    if not patience or not k:
        return patience
    tuned = float(p.get(budget_key) or 0)
    if tuned <= 0:
        return patience
    return max(1, int(round(patience * int(k) / tuned)))


# Parameters overriding the tuned pickle, set in the child from --params-json.
# `scripts/hyperopt_large.py` drives the budgeted runner below as its objective,
# and a search that could not vary the parameters would be measuring one
# configuration repeatedly. Kept as an override on top of the pickle rather than
# a replacement so a search can name only the parameters it varies and inherit
# the rest -- the population methods in particular carry `metric` and `patience`
# keys their optimisers require but no search should be choosing.
_PARAM_OVERRIDE = {}


def _params(method):
    from src.utils.experiment_utils import hyperparams_path
    path = hyperparams_path(PARAM_DIR.get(method, method))
    if not os.path.exists(path):
        raise SystemExit(f"no tuned parameters at {path}")
    with open(path, "rb") as f:
        p = dict(pickle.load(f))
    p.update(_PARAM_OVERRIDE)
    return p


def _run_random(A, seed, args):
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def _run_annealing(A, seed, args):
    from src.annealing.sa import annealing
    p = _params("annealing")
    perm, _ = annealing(A, steps=_knob(args, args.steps), temp=p["temp"], runs=4)
    return perm


def _run_annealing_centrality(A, seed, args):
    from src.annealing.sa_eigenvector_two_step import annealing
    p = _params("annealing_centrality")
    perm, _ = annealing(A, steps=_knob(args, args.steps), temp=p["temp"],
                        division_constant=p["division_constant"],
                        probability_constant=p["probability_constant"],
                        centrality_type="all")
    return perm


def _run_qsa(A, seed, args):
    from scipy.optimize import linear_sum_assignment

    from src.qsa.opt import QSA
    p = _params("qsa")
    qsa = QSA(max_iter=_knob(args, args.steps), tol=p.get("tol", 1e-8), rng=seed, verbose=False)
    res = qsa.solve(A=A, c=p.get("c", 1.0), P0=p.get("init_method", "barycenter"))
    _, col = linear_sum_assignment(-res["P"])
    return col


def _run_qsa_centrality(A, seed, args):
    """SGQSA: the same Frank-Wolfe solver under a centrality term.

    The guidance matrix comes from `restart_matrices`, the shared schedule both
    `run_qsa.py` and the tuner read, so the probe's arm is the deployed arm and
    not a third reading of the same parameters.
    """
    from scipy.optimize import linear_sum_assignment

    from src.qsa.qsa_centrality import CentralityQSA, restart_matrices
    from src.utils.objective import CENTRALITY_TYPES
    p = _params("qsa_centrality")
    # One probe run is one restart of the deployed arm, so it takes that
    # restart's slot in the schedule. `restart_matrices(A, p, 1)[0]` would pin
    # every run to the first entry -- under "all", eigenvector only, which is
    # neither the deployed arm nor its cost (betweenness is the expensive one).
    k = len(CENTRALITY_TYPES)
    M = restart_matrices(A, p, k)[args.restart % k]
    qsa = CentralityQSA(
        centrality_weight=p["centrality_weight"],
        centrality_type=p["centrality_type"],
        centrality_division_constant=p.get("centrality_division_constant", 1.0),
        max_iter=_knob(args, args.steps), tol=p.get("tol", 1e-8),
        rng=seed, verbose=False)
    res = qsa.solve(A=A, c=p.get("c", 1.0),
                    P0=p.get("init_method", "barycenter"), M=M)
    _, col = linear_sum_assignment(-res["P"])
    return col


def _run_basin(A, seed, args):
    import torch

    from src.basin.opt import BASIN
    torch.set_num_threads(1)
    guidance = None
    p = _params(getattr(args, "_basin_arm", None) or "basin")
    m = p["m"] if p.get("m_is_ratio", True) else int(p["m"])
    cfg = dict(
        m=m,
        gamma=p.get("gamma", 0.1) if p.get("constrain_dstoch", True) else 0.0,
        learning_rate=p.get("learning_rate", 0.01),
        fixed_point_penalty_weight=p.get("fixed_point_penalty_weight", 100.0),
        beta=p.get("beta", 0.1),
        lambda_ortho=p.get("lambda_ortho", 0.01) if p.get("constrain_ortho", True) else 0.0,
        ortho_form=p.get("ortho_form", "column"),
        rounding=p.get("rounding", "standard"),
        scheduler_factor=p.get("scheduler_factor", 0.1) if p.get("use_scheduler", True) else None,
        scheduler_patience=p.get("scheduler_patience", 10) if p.get("use_scheduler", True) else 100,
        init_method=p.get("init_method", "random"),
    )
    # The guided arm is the same solver with a non-zero centrality term and one
    # guidance matrix per restart, exactly as `run_basin.py` assembles it.
    if getattr(args, "_basin_arm", None) == "basin_centrality":
        from src.utils.objective import guidance_matrices, mixture_weights
        w = p.get("centrality_weight", 0.0)
        cfg["centrality_loss_weight"] = w
        if w > 0.0:
            # `fit`'s argument, not the constructor's: the weight is a property
            # of the objective and the matrix a per-restart input.
            guidance = torch.tensor(
                guidance_matrices(
                    A, p["centrality_type"], 1, mixture_weights(p),
                    p.get("centrality_division_constant", 1.0))[0],
                dtype=torch.float32)
    perm, _, _ = BASIN(A=A, use_GPU=False, max_iter=_knob(args, 2000),
                       seed=seed, **cfg).fit(centrality_matrix=guidance)
    return np.argmax(perm, axis=1)


def _run_basin_centrality(A, seed, args):
    args._basin_arm = "basin_centrality"
    try:
        return _run_basin(A, seed, args)
    finally:
        args._basin_arm = None


def _tabu(A, seed, guided, args=None):
    from src.tabu.tabu import robust_tabu
    from src.tabu.tabu_centrality import guided_tabu
    method = "tabu_centrality" if guided else "tabu"
    p = _params(method)
    from src.utils.objective import max_fixed_points
    common = dict(iterations=_knob(args, int(p["iterations"])),
                  tenure_lo=p["tenure_lo_ratio"],
                  tenure_hi=p["tenure_lo_ratio"] + p["tenure_span"],
                  runs=4, seed=seed,
                  # The 0.25n admissibility cap, which is what the runners pass
                  # (`run_tabu.py`) and is not in the pickle -- it is a property
                  # of the method, so it has to be restated here or the probe
                  # would score a regime nobody deploys. It was `fp=0` while
                  # this file only produced cost curves.
                  fp=max_fixed_points(A.shape[0]),
                  patience=_scaled_patience(args, p, "iterations"))
    if guided:
        state, _ = guided_tabu(A, centrality_type=p["centrality_type"],
                               beta=p["beta"],
                               candidate_fraction=p["candidate_fraction"],
                               weights=p.get("weights"),
                               # Defaults reproduce the mask-only arm, so a
                               # pickle predating the bias channel behaves as it
                               # did before; the large-n search sets them.
                               guidance_mode=p.get("guidance_mode", "mask"),
                               bias_strength=p.get("bias_strength", 0.0),
                               **common)
    else:
        state, _ = robust_tabu(A, **common)
    return state


def _tabu_hybrid(A, seed, args=None):
    """SGTS as reported: the UCB1/racing bandit over guidance arms.

    One pull is one restart, so the equal-total-budget assertion inside
    `hybrid_tabu` is `runs * iterations` -- under the probe `iterations` is the
    calibrated knob, which keeps the hybrid on exactly the wall budget every
    other arm gets rather than four configurations' worth of it.
    """
    from src.tabu.hybrid import hybrid_tabu, DEFAULT_ARMS
    from src.utils.objective import max_fixed_points
    from src.utils.objective import mixture_weights
    p = _params("tabu_hybrid")
    runs = int(p.get("runs", 8))
    iterations = _knob(args, int(p["iterations"]))
    state, _sp = hybrid_tabu(
        A, iterations=iterations,
        tenure_lo=p["tenure_lo_ratio"],
        tenure_hi=p["tenure_lo_ratio"] + p["tenure_span"],
        runs=runs, centrality_type=p["centrality_type"], beta=p["beta"],
        weights=mixture_weights(p), arms=p.get("arms", DEFAULT_ARMS),
        policy=p.get("policy", "racing"), r0_frac=p.get("r0_frac", 0.5),
        ucb_c=p.get("ucb_c", 1.0), budget=runs * iterations, seed=seed,
        fp=max_fixed_points(A.shape[0]),
        patience=_scaled_patience(args, p, "iterations"))
    return state


def _run_population(A, seed, args, module, method):
    import importlib
    mod = importlib.import_module(module)
    p = _params(method)
    p.pop("metric", None)
    # The tuned pickles carry `n_runs` (4 for DE, 4 for PSO), which collides with
    # the probe's own `n_runs=1`: one restart inside the wall budget is what makes
    # the arms comparable, so the probe's value wins and the tuned one is dropped.
    p.pop("n_runs", None)
    # `guidance_blend` is the tuner's name for the guided arms' mode, which the
    # optimisers read as `centrality_type`; as in `run_method`, it is dropped and
    # its weights passed through `mixture_weights`.
    if "guidance_blend" in p:
        from src.utils.objective import mixture_weights
        del p["guidance_blend"]
        p["weights"] = mixture_weights(p)
    if getattr(args, "knob", None):
        p["patience"] = _scaled_patience(args, p, "max_iter")
        p["max_iter"] = int(args.knob)
    P, _, _ = mod.optimize_multiple_runs(A, n_runs=1, seed=seed, **p)
    return np.asarray(P).argmax(axis=1)


def _run_ga(path, idx, seed, guided, args=None):
    # `genetic` is the guided arm and `genetic_nocg` the plain one -- the naming
    # is the repo's, not a typo; `run_genetic_centrality.py:21` imports the
    # former and `run_genetic.py:21` the latter.
    module = ("src.genetic_algorithm.genetic" if guided
              else "src.genetic_algorithm.genetic_nocg")
    # The GA's budget is SYM_GA_STAGNATION -- migrations without improvement
    # before a run gives up. params.py reads the environment once at import, so
    # this must be set before the module is imported, and it only reaches the
    # islands pool because they are children of this process.
    if getattr(args, "knob", None):
        os.environ["SYM_GA_STAGNATION"] = str(int(args.knob))
    import importlib
    mod = importlib.import_module(module)
    _, perm = mod.islands(path, idx, np.random.default_rng(seed))
    return np.asarray(perm)


ADAPTERS = {
    "random": _run_random,
    "annealing": _run_annealing,
    "annealing_centrality": _run_annealing_centrality,
    "qsa": _run_qsa,
    "basin": _run_basin,
    "tabu": lambda A, s, a: _tabu(A, s, False, a),
    "tabu_centrality": lambda A, s, a: _tabu(A, s, True, a),
    "pso": lambda A, s, a: _run_population(A, s, a, "src.pso.pso", "pso"),
    "pso_centrality": lambda A, s, a: _run_population(
        A, s, a, "src.pso.pso_centrality", "pso_centrality"),
    "tabu_hybrid": lambda A, s, a: _tabu_hybrid(A, s, a),
    "qsa_centrality": _run_qsa_centrality,
    "basin_centrality": _run_basin_centrality,
    "de": lambda A, s, a: _run_population(A, s, a, "src.de.de", "de"),
    "de_centrality": lambda A, s, a: _run_population(
        A, s, a, "src.de.de_centrality", "de_centrality"),
}


# --------------------------------------------------------------------------
# child mode: one method, one graph, one run
# --------------------------------------------------------------------------

def run_child(args):
    if getattr(args, "params_json", None):
        global _PARAM_OVERRIDE
        with open(args.params_json) as f:
            _PARAM_OVERRIDE = json.load(f)
    with open(args.graph, "rb") as f:
        A = np.asarray(pickle.load(f)[args.index], dtype=float)

    t0 = time.time()
    if args.method in ("ga", "ga_cg"):
        perm = _run_ga(args.graph, args.index, args.seed,
                       args.method == "ga_cg", args)
    else:
        perm = ADAPTERS[args.method](A, args.seed, args)
    elapsed = time.time() - t0

    s, sp, F = scores(A, perm)
    # ru_maxrss is the high-water mark of this process only; the GA's islands
    # run in children, so its figure is the parent's and understates the true
    # footprint. Flagged in the output rather than silently mixed in.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    if args.method in ("ga", "ga_cg"):
        rss_children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
        rss = max(rss, rss_children)
    payload = {"seconds": elapsed, "s": s, "sprime": sp,
               "fixed_points": F, "rss_mb": rss}
    if getattr(args, "planted", False):
        payload.update(planted_recovery(A, perm))
    print("PROBE_RESULT " + json.dumps(payload))
    return 0


# --------------------------------------------------------------------------
# parent mode
# --------------------------------------------------------------------------

def _child_env():
    env = dict(os.environ)
    for v in _THREAD_VARS:
        env[v] = "1"
    return env


class _CoreBudget:
    """A counting semaphore in units of cores rather than tasks.

    `threading.Semaphore` can only be acquired one permit at a time, so a
    ten-core GA task would have to take ten separate permits and could deadlock
    against another GA task holding five. A condition variable over an integer
    is both simpler and safe: a waiter wakes, checks whether its whole weight
    fits, and either takes it or waits again.
    """

    def __init__(self, cores):
        self.free = cores
        self.total = cores
        self._cv = threading.Condition()

    def acquire(self, weight):
        weight = min(weight, self.total)
        with self._cv:
            while self.free < weight:
                self._cv.wait()
            self.free -= weight

    def release(self, weight):
        weight = min(weight, self.total)
        with self._cv:
            self.free += weight
            self._cv.notify_all()


def run_task(task, args, env, budget=None):
    path, idx, gtype, n, dens, rew, method = task
    weight = METHOD_CORES.get(method, 1)
    if budget is not None:
        budget.acquire(weight)
    try:
        if args.budget and method in BUDGET_KNOB:
            return _run_budgeted(task, args, env)
        return _run_task(task, args, env)
    finally:
        if budget is not None:
            budget.release(weight)


def _run_budgeted(task, args, env):
    """Spend a fixed wall-clock budget on one (method, graph).

    A fixed *iteration* count is not comparable across n: per-iteration cost
    grows with n at a different rate for every method, so the same number buys
    a thorough search at n=200 and a rounding error at n=2000. A fixed wall
    budget is comparable, but only if each method is actually given work enough
    to consume it -- killing a run at the deadline throws away its result and
    records nothing.

    Three stages, all as separate processes (the GA reads its budget from the
    environment at import, so it cannot be re-budgeted in-process):

    1. calibration -- a cheap rung that measures seconds per knob unit at this n;
    2. fill -- one rung at the knob predicted to consume the remaining budget;
    3. restarts -- fresh seeds at that knob until the budget runs out.

    Stage 3 is what makes the budget equal rather than nominal. QSA converges by
    tolerance and ignores a larger `max_iter` entirely, so without restarts it
    would spend a fraction of a second against everyone else's fifteen minutes.
    Restarting is also what the methods already do internally (`runs=4`), so it
    is the same currency, not an advantage handed to the early finishers.

    The best permutation over every completed run is reported, with the number
    of runs and the knob reached recorded alongside -- both are themselves
    scaling results.
    """
    method = task[-1]
    knob = BUDGET_KNOB[method]
    t_start = time.time()

    def remaining():
        return args.budget - (time.time() - t_start)

    # Every scored run -- ramp, fill or restart -- is the next restart of the
    # method, so a guided arm that cycles its guidance across restarts
    # (SGQSA under "all") cycles across these too.
    counter = iter(range(10**9))

    def run(**kw):
        return _run_task(task, args, env, restart=next(counter), **kw)

    # Ramp: double the knob until one rung costs a measurable slice of the
    # budget. Every rung is a real scored run, so nothing is wasted, and the
    # first rung is cheap enough to survive the largest n.
    best = run(knob=knob, timeout=remaining())
    best["knob"] = knob
    best["rung"] = "ramp"
    if best["status"] != "ok":
        return best
    spent = float(best["seconds"])
    while (spent < RAMP_TARGET * args.budget
           and knob * 2 <= KNOB_MAX
           and remaining() > 0.5 * args.budget):
        knob *= 2
        rung = run(knob=knob, timeout=remaining())
        if rung["status"] != "ok":
            knob //= 2
            break
        rung["knob"] = knob
        rung["rung"] = "ramp"
        spent = float(rung["seconds"])
        best = _better(best, rung)

    # Fill: one rung at the knob predicted to consume what is left. Skipped when
    # the ramp never cost enough to extrapolate from -- below a second we would
    # be measuring interpreter startup, not the method.
    if spent >= 1.0 and remaining() >= 0.25 * args.budget:
        fill_knob = int(min(KNOB_MAX,
                            max(knob + 1, knob * (0.85 * remaining()) / spent)))
        fill = run(knob=fill_knob, timeout=remaining())
        fill["knob"] = fill_knob
        fill["rung"] = "fill"
        if fill["status"] == "ok":
            knob = fill_knob
            best = _better(best, fill)
        else:
            # Not survivable at the larger knob: keep the ramp result and say so.
            best["detail"] = (f"fill knob={fill_knob} {fill['status']}: "
                              f"{fill['detail']}")[:300]

    runs = 1
    # Each restart must fit in what is left, or it is a guaranteed kill.
    while remaining() > 0.25 * args.budget:
        extra = run(knob=knob, timeout=remaining(), seed=args.seed + runs)
        runs += 1
        if extra["status"] != "ok":
            break
        extra["knob"] = knob
        extra["rung"] = "restart"
        best = _better(best, extra)

    best["runs"] = runs
    best["knob"] = knob
    best["seconds"] = round(time.time() - t_start, 2)
    return best


def _better(a, b):
    """The row with the lower S', carrying the other's bookkeeping forward."""
    try:
        return b if float(b["sprime"]) < float(a["sprime"]) else a
    except (TypeError, ValueError):
        return a


def _run_task(task, args, env, knob=None, timeout=None, seed=None, restart=0):
    path, idx, gtype, n, dens, rew, method = task
    if timeout is None:
        timeout = METHOD_TIMEOUT.get(method, args.timeout)
    cmd = [sys.executable, os.path.abspath(__file__), "--child",
           "--method", method, "--graph", path, "--index", str(idx),
           "--seed", str(args.seed if seed is None else seed),
           "--steps", str(args.steps), "--restart", str(restart)]
    if knob:
        cmd += ["--knob", str(int(knob))]
    if getattr(args, "params_json", None):
        cmd += ["--params-json", args.params_json]
    # Only the two planted families have a map to recover. Passed per task
    # rather than set globally, so a mixed corpus scores each family correctly.
    planted = gtype in ("LRM_ER_rewired", "MMM_swapped")
    if planted:
        cmd += ["--planted"]
    row = {"method": method, "graph_type": gtype, "n": n, "density": dens,
           "rew": rew, "index": idx, "status": "ok", "seconds": "",
           "sprime": "", "s": "", "fixed_points": "", "rss_mb": "", "knob": "",
           "rung": "", "runs": 1, "detail": "",
           "planted_exact": "", "planted_frac": "", "planted_cayley": "",
           "planted_sprime": ""}
    t0 = time.time()
    pgid = None
    try:
        # start_new_session so a timeout can kill the whole process group --
        # the GA and torch both leave workers behind that a bare kill misses.
        # It also takes the child out of the job's session, so it has to be
        # registered with _LIVE_PGIDS or a qdel of the parent orphans it.
        proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True)
        # start_new_session makes the child its own group leader, so the pgid
        # is the pid. Captured here rather than re-derived later: communicate()
        # reaps the child, after which getpgid raises ProcessLookupError and a
        # stale entry would be left in the set.
        pgid = proc.pid
        with _LIVE_LOCK:
            _LIVE_PGIDS.add(pgid)
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, signal.SIGKILL)
            proc.communicate()
            row.update(status="timeout", seconds=round(time.time() - t0, 1),
                       detail=f"killed at {timeout}s")
            return row
        if proc.returncode != 0:
            tail = (err or "").strip().splitlines()
            oom = any("MemoryError" in t or "Cannot allocate" in t
                      or "out of memory" in t.lower() for t in tail)
            row.update(status="oom" if oom else "error",
                       seconds=round(time.time() - t0, 1),
                       detail=(tail[-1][:300] if tail else f"rc={proc.returncode}"))
            return row
        line = [ln for ln in out.splitlines() if ln.startswith("PROBE_RESULT ")]
        if not line:
            row.update(status="error", detail="no PROBE_RESULT line")
            return row
        res = json.loads(line[-1][len("PROBE_RESULT "):])
        row.update(seconds=round(res["seconds"], 2), s=res["s"], sprime=res["sprime"],
                   fixed_points=res["fixed_points"], rss_mb=round(res["rss_mb"], 1))
        for k in ("planted_exact", "planted_frac", "planted_cayley",
                  "planted_sprime"):
            if k in res:
                row[k] = res[k]
    except Exception as exc:  # noqa: BLE001 -- a probe must record its own failures
        row.update(status="error", detail=f"{type(exc).__name__}: {exc}"[:300])
    finally:
        # Deregister on every path, so _reap_children never signals a pgid that
        # has been recycled onto some other user's process.
        if pgid is not None:
            with _LIVE_LOCK:
                _LIVE_PGIDS.discard(pgid)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--method", help=argparse.SUPPRESS)
    ap.add_argument("--graph", help=argparse.SUPPRESS)
    ap.add_argument("--index", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--knob", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--restart", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--params-json", default=None,
                    help="JSON file of parameters overriding the tuned pickle. "
                         "Used by scripts/hyperopt_large.py to drive this "
                         "runner as a search objective.")

    ap.add_argument("--per-type", type=int, default=1,
                    help="graphs per (type, size, density) cell (default 1). "
                         "Raising it is how the probe becomes an experiment.")
    ap.add_argument("--sizes", default="200,500,1000", help="node counts, comma-separated")
    ap.add_argument("--densities", default="0.15,0.4", help="edge densities, comma-separated")
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS),
                    help="methods to probe, comma-separated")
    ap.add_argument("--timeout", type=int, default=300,
                    help="hard wall-clock cap per (method, graph), seconds")
    ap.add_argument("--workers", type=int, default=0,
                    help="concurrent tasks (default: available cores)")
    ap.add_argument("--steps", type=int, default=30000,
                    help="step budget for the methods whose runners take one")
    ap.add_argument("--budget", type=int, default=0,
                    help="wall-clock seconds to spend per (method, graph). "
                         "Non-zero switches from a fixed iteration count to a "
                         "calibrated budget: see _run_budgeted. 0 keeps the "
                         "tuned iteration counts and the --timeout cap.")
    ap.add_argument("--families", default="BA,ER,LRM_ER_rewired",
                    help="graph families, comma-separated")
    ap.add_argument("--rewiring", type=int, default=3,
                    help="LRM rewiring level (single-level spelling, kept so "
                         "the cost-curve invocation is unchanged)")
    ap.add_argument("--rewirings", default=None,
                    help="LRM rewiring levels, comma-separated. Overrides "
                         "--rewiring and is the form the quality probe uses: "
                         "rew0 is the rung whose planted half-swap is an exact "
                         "automorphism, so a non-zero S' there is search "
                         "failure and not instance hardness.")
    ap.add_argument("--rew-mode", choices=("nodes", "edges"), default="nodes",
                    help="how to read the rewiring percentage. 'nodes' is the "
                         "V1 reading this probe shipped with; 'edges' is the "
                         "adopted v7 one and also brings the connectivity "
                         "filter, so the corpus matches data/test/. Use a "
                         "distinct --data-dir: the filenames are the same.")
    ap.add_argument("--planted", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--generate-only", action="store_true",
                    help="write the corpus and exit. Run this once before "
                         "submitting per-method jobs: they share one corpus "
                         "directory and would otherwise race to create it.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", default="data/scalability")
    ap.add_argument("--out", default="results/scalability_probe.csv")
    args = ap.parse_args()

    if args.child:
        return run_child(args)

    # Parent only. Registered before the first child is spawned so a qdel --
    # which sends SIGTERM to the job session, then SIGKILL -- takes the
    # children down with the parent instead of orphaning them onto the node.
    signal.signal(signal.SIGTERM, _reap_children)
    signal.signal(signal.SIGINT, _reap_children)
    atexit.register(_reap_children)

    from src.utils.cluster import available_cores
    sizes = [int(x) for x in args.sizes.split(",")]
    densities = [float(x) for x in args.densities.split(",")]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in methods if m not in ADAPTERS and m not in ("ga", "ga_cg")]
    if unknown:
        raise SystemExit(f"unknown methods: {unknown}")

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    rewirings = ([int(r) for r in args.rewirings.split(",") if r.strip()]
                 if args.rewirings else None)
    files = generate_corpus(sizes, densities, args.per_type, args.seed,
                            os.path.join(PROJECT_ROOT, args.data_dir),
                            families=families, rewiring=args.rewiring,
                            rewirings=rewirings, rew_mode=args.rew_mode)
    if args.generate_only:
        print(f"corpus ready: {len(files)} graphs")
        return 0
    # Method-major: one method is carried across the whole corpus before the next
    # starts, so a run cut short by walltime yields complete rows for the methods
    # it reached rather than a ragged prefix of every method. METHOD_LAST is
    # deferred within that order; the sort is stable, so everything else keeps
    # the order it was requested in.
    methods = sorted(methods, key=lambda m: m in METHOD_LAST)
    tasks = [(p, i, t, n, d, r, m)
             for m in methods for (p, i, t, n, d, r) in files]

    cores = args.workers or available_cores()
    # Tasks cost different numbers of cores -- the GA's islands() opens a pool of
    # ten, everything else is one thread. Sizing the pool by the most expensive
    # method would throttle the 14 single-threaded methods to the GA's width; a
    # pool sized in tasks would oversubscribe tenfold whenever GA tasks bunch up.
    # Instead the pool is wide and a core semaphore admits each task against its
    # own weight, so the node stays at `cores` whatever the mix.
    workers = max(1, cores)
    budget = _CoreBudget(cores)

    # Under --budget a task costs up to two rungs, together capped at the budget
    # plus the fill rung's own overrun allowance -- hence the 2x in the estimate.
    per_task = 2 * args.budget if args.budget else args.timeout
    print(f"probe: {len(tasks)} tasks ({len(files)} graphs x {len(methods)} methods)")
    print(f"  families  : {families}   rewiring: "
          f"{rewirings or [args.rewiring]}% of "
          f"{'edges (v7)' if args.rew_mode == 'edges' else 'nodes (V1)'}")
    print(f"  sizes     : {sizes}   densities: {densities}   per cell: {args.per_type}")
    if args.budget:
        print(f"  budget    : {args.budget}s wall clock per (method, graph), calibrated")
    else:
        print(f"  timeout   : {args.timeout}s per task, fixed iteration counts")
    print(f"  workers   : up to {workers} tasks against a {cores}-core budget")
    print(f"  worst case: {len(tasks) * per_task / workers / 3600:.1f} h")
    print(f"  out       : {args.out}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fields = ["method", "graph_type", "n", "density", "rew", "index",
              "status", "seconds", "s", "sprime", "fixed_points", "rss_mb",
              "knob", "rung", "runs", "detail",
              "planted_exact", "planted_frac", "planted_cayley",
              "planted_sprime"]
    env = _child_env()
    done = 0
    # Written row by row and flushed: a probe that is killed halfway must still
    # leave behind everything it had measured up to that point.
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # as_completed, not map: map yields in submission order, so a single
            # slow task at the head withholds every row behind it and the log
            # reads as a stall. Row order in the CSV is then arrival order, which
            # nothing downstream depends on.
            futures = [pool.submit(run_task, t, args, env, budget) for t in tasks]
            for fut in as_completed(futures):
                row = fut.result()
                w.writerow(row)
                fh.flush()
                done += 1
                print(f"[{done}/{len(tasks)}] {row['method']:20s} "
                      f"{row['graph_type']:15s} n={row['n']:5d} d={row['density']} "
                      f"{row['status']:8s} {row['seconds']}s "
                      f"rss={row['rss_mb']}MB {row['detail']}", flush=True)
    print("probe complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
