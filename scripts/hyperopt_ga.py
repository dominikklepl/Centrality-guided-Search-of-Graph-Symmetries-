#!/usr/bin/env python3
"""Optuna search over the GA / SGGA islands model, on the training set.

Every other method in the study was tuned; GA and SGGA never were, and the
submitted values (population 90, 10 islands, pcx 0.1, pmut 0.15, 100 generations
per migration, elite 30, tournament 3, and for SGGA a centrality term weighted
10 against a mismatch that is misnormalised by a factor of n) are simply what
the original implementation shipped with. This script closes that gap, using the
same objective, the same training graphs and the same one-run-per-graph protocol
as the SA, SGSA, QSA and BASIN searches: ``--metric sprime --weighting pairs``.

**Why this is not just another hyperopt_*.py.** Two structural differences from
the other searches force a separate runner rather than a call into
``hc.map_graphs``:

* ``islands()`` opens its own ``multiprocessing.Pool`` of 10 island workers. A
  ``multiprocessing.Pool`` worker is daemonic and may not have children, so the
  graph-level parallelism has to come from a ``ProcessPoolExecutor``, whose
  workers are not daemonic. It also means the graph-level concurrency is
  ``cores // 10``, not ``cores``: three graphs at a time on a 32-core node.
* The parameters reach the algorithm through the environment (see
  ``src/genetic_algorithm/params.py``), read once at import. A worker process
  that has already imported the GA modules for trial k cannot be reused for
  trial k+1, so each trial gets a fresh executor whose initialiser sets the
  environment before any GA import happens.

**Search space.** ``ISLANDS`` is held at 10 throughout. It is simultaneously an
algorithm parameter and the size of the worker pool, so varying it would change
the search behaviour and the job's core footprint together, and no measurement
afterwards could separate the two. The budget knobs (``stagnation_limit``,
``restart_period``) and ``cx_order_p`` are held at their shipped values as well,
and what remains is searched over ranges about a factor of two either side of
the shipped configuration -- the space has to be small because a GA trial costs
hours, so this search gets 60 trials where BASIN got 500. That configuration is
itself enqueued as the first trial, which floors the outcome: the best trial can
only be at least as good as what is already published. Searched knobs are the
two operator probabilities, the elite fraction and the tournament size, plus,
for SGGA only, the two guided-fitness knobs. The population size and the
generations per migration are *not* searched -- they are the run's compute
budget, and are held with the other budget knobs in ``FIXED``:

``mismatch_norm``
    ``published`` reproduces the submitted expression ``mdiff / n*(n-1)/2``,
    whose missing parentheses make the mismatch grow like n^2 and the centrality
    term's share of the objective collapse with graph size -- 21.9% at n=20
    against 1.3% at n=100. ``pairs`` divides by the true pair count, which makes
    that share essentially flat in n. Which is better is an empirical question,
    so both are in the space rather than one being fixed by assumption.
``guidance_weight``
    The weight on the centrality term, searched log-scaled because the two
    normalisations put the interesting range three orders of magnitude apart.

``random_mutation_p`` is searched for SGGA only. It is the probability that a
mutation is an unbiased random swap rather than the centrality-guided operator,
so it is SGGA's second guidance channel; under the unguided variant both
branches are plain random swaps and the parameter is inert.

**Where the parallelism is.** In the trial, never across trials -- the same
choice the other four searches make, and for the same reason: concurrent trials
let cheap configurations finish first and seed the sampler while expensive ones
are still running, which fits TPE to a fast-and-cheap subsample. The difference
here is only that one trial's 60 graphs do not fit on one node: three at a time
is twenty waves. So the evaluations of a single configuration are spread over
the chunks of a multi-node job through ``scripts/dist_pool.py``, while the
Optuna loop stays one sequential process on the leader chunk. Set
``SYM_GA_DIST_PORT`` to turn that on; without it the trial falls back to a local
process pool, which is what a laptop run or a smoke test wants.

The variant is selected by ``SYM_GA_VARIANT`` rather than by a flag, because it
also has to reach the worker processes, where it decides which ``islands()`` is
imported. It rides on the same mechanism as every other GA parameter instead of
being a special case in the CLI that ``hyperopt_common.parse_args`` would have
to learn about for one method.

Usage -- one process, sequential in trials, evaluating each configuration on
whatever workers have attached:

    SYM_GA_VARIANT=sgga python scripts/hyperopt_ga.py --metric sprime \\
        --weighting pairs --trials 60 \\
        --storage runs/optuna/ga_cg_sprime_pairs.journal \\
        --study-name ga_cg_optimization_sprime_pairs

or, on the cluster, ``bash pbs/submit_ga_tuning.sh``, which submits one
multi-chunk job per variant.
"""

import json
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import optuna

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import hyperopt_common as hc  # noqa: E402

#: Islands, held fixed -- see the module docstring.
ISLANDS = 10

N_TRIALS = 150
SEED = 42

# Set in __main__ from the CLI; module level so objective() can read them.
METRIC = "sprime"
WEIGHTING = "pairs"
VARIANT = "sgga"
BATCHES = []
GRAPH_WORKERS = 1
#: Where per-trial per-graph records are appended, for the sensitivity table.
TRIAL_LOG = None
#: The cross-node work queue, or None for a single-machine run.
DIST = None


def _init_worker(env):
    """Set the GA parameters in the child, before any GA module is imported.

    ``params.py`` reads the environment at import time, so this has to run
    before the first task lands. That is exactly what a ProcessPoolExecutor
    initialiser guarantees, provided the task function does its GA imports
    locally rather than at module scope -- which is why the imports in
    ``evaluate_graph`` are where they are.
    """
    os.environ.update(env)
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # torch is not part of the GA stack
        pass


def evaluate_graph(path, index, seed, metric):
    """One training graph, one run, under whatever the environment says.

    Returns a record rather than a bare number so a failed graph can be
    distinguished from a graph that legitimately scored badly. A trial that
    loses graphs to errors is not comparable with one that did not, and the
    caller checks for that instead of silently averaging the survivors.
    """
    import pickle

    if os.environ.get("SYM_GA_VARIANT", "sgga") == "sgga":
        from src.genetic_algorithm.genetic import islands
    else:
        from src.genetic_algorithm.genetic_nocg import islands

    import contextlib
    import io

    try:
        start = time.time()
        with contextlib.redirect_stdout(io.StringIO()):  # islands() is very chatty
            _, permutation = islands(path, index, np.random.default_rng(seed))
        elapsed = time.time() - start

        with open(path, "rb") as fh:
            A = pickle.load(fh)[index]

        P = hc.perm_to_matrix(permutation, A.shape[0])
        metrics = hc.symmetry_metrics(A, P)
        return {
            "path": os.path.relpath(path, PROJECT_ROOT),
            "index": index,
            "n": int(A.shape[0]),
            "score": hc.objective_score(A, P, metric=metric),
            "S": metrics["S"],
            "S_prime": metrics["S_prime"],
            "fixed_points": metrics["fixed_points"],
            "seconds": elapsed,
        }
    except Exception as exc:
        traceback.print_exc()
        return {
            "path": os.path.relpath(path, PROJECT_ROOT),
            "index": index,
            "error": repr(exc),
        }


#: The configuration the implementation shipped with, in the coordinates of the
#: search space below. Seeded as the first trial (see `enqueue_baseline`) and
#: used as the centre the ranges are drawn around.
BASELINE = {
    "N": 90,
    "pcx": 0.1,
    "pmut": 0.15,
    "steps": 100,
    "elite_frac": 30 / 90,
    "tournament_size": 3,
    "random_mutation_p": 0.1,
    "mismatch_norm": "published",
    "guidance_weight": 10.0,
}

#: Held at the shipped value rather than searched. `stagnation_limit` and
#: `restart_period` are the stopping and restart rules, i.e. the run's compute
#: budget: letting the search shrink them would buy a cheap trial a better score
#: per unit of work, and letting it grow them would let the GA buy accuracy with
#: compute no other method in the study was given. `cx_order_p` mixes the two
#: crossover operators and is the least consequential knob the model exposes.
#:
#: `N` and `steps` joined them on 2026-08-01. They are budget by the same
#: argument -- the work one run does is roughly `N * steps * islands`, so a
#: search free to raise either buys accuracy with compute -- and the ranges they
#: had (50-120 and 50-150) spanned a 3.6-fold difference in total work between
#: the cheapest and most expensive configuration. Holding them makes the GA
#: consistent with SA and SGSA, whose step count is hard-coded, with QSA and
#: BASIN, whose `max_iter` is fixed, with pso/aco/de, which share
#: SYM_POP_MAX_ITER across both arms, and with tabu, whose iteration count was
#: pinned for the same reason. It also drops the space from six dimensions to
#: four (nine to seven for SGGA), which matters more here than anywhere else:
#: this search gets 60 trials, not 500.
FIXED = {
    "stagnation_limit": 50,
    "restart_period": 10,
    "cx_order_p": 0.3,
    "N": 90,
    "steps": 100,
}


def suggest_params(trial):
    """The search space: narrow, centred on the shipped configuration.

    Sixty trials is an order of magnitude fewer than the SA, QSA and BASIN
    searches got, because a GA trial costs hours where theirs cost seconds. A
    space wide enough to be worth 500 trials would simply be undersampled at 60,
    so the ranges span roughly a factor of two either side of the shipped values
    instead of the whole plausible domain, and the three least informative
    parameters are fixed outright (see FIXED).

    ``elite_size`` is searched as a fraction of ``N`` rather than as a count.
    The two are not independent -- an elite of 30 means something different in a
    population of 40 than in one of 120 -- and the fraction is the coordinate in
    which the shipped value is a single point rather than a diagonal.
    """
    params = {
        "pcx": trial.suggest_float("pcx", 0.05, 0.4),
        "pmut": trial.suggest_float("pmut", 0.05, 0.4),
        "elite_frac": trial.suggest_float("elite_frac", 0.1, 0.5),
        "tournament_size": trial.suggest_int("tournament_size", 2, 5),
    }
    if VARIANT == "sgga":
        params["random_mutation_p"] = trial.suggest_float("random_mutation_p", 0.0, 0.5)
        params["mismatch_norm"] = trial.suggest_categorical(
            "mismatch_norm", ["published", "pairs"]
        )
        # Log-scaled and wide: the two normalisations put the interesting range
        # about two orders of magnitude apart, since `published` divides the
        # mismatch by n^2/2 and `pairs` by n(n-1)/2.
        params["guidance_weight"] = trial.suggest_float(
            "guidance_weight", 1e-2, 30.0, log=True
        )
    params.update(FIXED)
    params["elite_size"] = max(1, int(round(params["elite_frac"] * params["N"])))
    return params


def enqueue_baseline(study):
    """Make the shipped configuration the first trial, once per study.

    Not a warm start in the sense that would leak anything: these values were
    never fitted to any of our data -- tuned or untuned, they are what the
    original implementation shipped with, and the test set has no part in them.
    What seeding them buys is a floor. The search reports the best trial it saw,
    so including the incumbent guarantees the tuned parameters cannot be worse
    than the published ones on the training objective, which is the one property
    a retune of already-published results has to have.

    It is a deviation from the other four searches, which started cold, and the
    Methods should say so.
    """
    point = dict(BASELINE)
    # `N` and `steps` are held in FIXED rather than searched, so the objective
    # never asks for them; enqueueing them would leave them dangling in the trial
    # record. Their BASELINE entries stay because FIXED takes its values from
    # them -- the baseline is still the point the space is centred on.
    for key in ("N", "steps"):
        point.pop(key)
    if VARIANT != "sgga":
        # The unguided arm does not sample these, and enqueueing a parameter the
        # objective never asks for would leave it dangling in the trial record.
        for key in ("random_mutation_p", "mismatch_norm", "guidance_weight"):
            point.pop(key)
    # skip_if_exists keeps a resumed job from re-running the baseline it already
    # evaluated before it hit walltime.
    study.enqueue_trial(point, skip_if_exists=True)


def params_to_env(params):
    """The environment a worker needs to realise ``params``."""
    env = {
        "SYM_GA_VARIANT": VARIANT,
        "SYM_GA_ISLANDS": str(ISLANDS),
        "SYM_GA_N": str(params["N"]),
        "SYM_GA_PCX": repr(params["pcx"]),
        "SYM_GA_PMUT": repr(params["pmut"]),
        "SYM_GA_STEPS": str(params["steps"]),
        "SYM_GA_STAGNATION": str(params["stagnation_limit"]),
        "SYM_GA_RESTART_PERIOD": str(params["restart_period"]),
        "SYM_GA_ELITE": str(params["elite_size"]),
        "SYM_GA_CX_ORDER_P": repr(params["cx_order_p"]),
        "SYM_GA_TOURNAMENT": str(params["tournament_size"]),
    }
    if VARIANT == "sgga":
        env["SYM_GA_RANDOM_MUTATION_P"] = repr(params["random_mutation_p"])
        env["SYM_GA_MISMATCH_NORM"] = params["mismatch_norm"]
        env["SYM_GA_GUIDANCE_WEIGHT"] = repr(params["guidance_weight"])
    return env


def graph_seed(trial_number, path, index):
    """Seed for one (trial, graph) run.

    Depends on the graph and on the trial, not on the parameters: two trials
    that happen to sample the same configuration then agree exactly, while a
    single configuration is not judged on one lucky initial population repeated
    sixty times.
    """
    import zlib

    # crc32 rather than hash(): str.__hash__ is salted per process unless
    # PYTHONHASHSEED is pinned, which would make a resumed search disagree with
    # the trials already in the journal.
    return (
        SEED
        + 7919 * trial_number
        + 1000 * index
        + zlib.crc32(os.path.basename(path).encode()) % 977
    ) % (2**31)


def make_tasks(batch, env, trial_number):
    """The unit of work handed to a graph worker, local or remote.

    Paths are absolutised: a remote worker is started by pbsdsh and does not
    necessarily inherit the leader's working directory.
    """
    return [
        {
            "env": env,
            "path": os.path.abspath(path),
            "index": index,
            "seed": graph_seed(trial_number, path, index),
            "metric": METRIC,
        }
        for path, index, _ in batch
    ]


def evaluate_batch(tasks, env):
    """One batch of graphs, everywhere at once.

    With DIST set, the batch goes to the workers spread over the job's chunks;
    without it, to a local pool. The local pool is created per batch and torn
    down after, because params.py reads the environment at import time, so a
    worker that has imported the GA modules is pinned to one configuration and
    cannot be reused by the next trial. `spawn` for the same reason -- a forked
    worker would inherit whatever the parent has already imported, and the
    guarantee that the environment is read before the first GA import is the
    whole mechanism here.
    """
    if DIST is not None:
        return DIST.map(tasks)

    with ProcessPoolExecutor(
        max_workers=GRAPH_WORKERS,
        initializer=_init_worker,
        initargs=(env,),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        return list(
            pool.map(
                evaluate_graph,
                [t["path"] for t in tasks],
                [t["index"] for t in tasks],
                [t["seed"] for t in tasks],
                [t["metric"] for t in tasks],
            )
        )


def objective(trial):
    params = suggest_params(trial)
    env = params_to_env(params)
    trial.set_user_attr("resolved_params", dict(params, islands=ISLANDS))

    scores, seen, seconds = [], [], 0.0
    for step, batch in enumerate(BATCHES, start=1):
        records = evaluate_batch(make_tasks(batch, env, trial.number), env)

        failed = [r for r in records if "error" in r]
        if failed:
            # Averaging the survivors would compare this trial with the others
            # on a different graph set; fail it instead.
            raise RuntimeError(
                f"{len(failed)}/{len(records)} graphs failed, first: "
                f"{failed[0]['error']}"
            )

        if TRIAL_LOG is not None:
            with open(TRIAL_LOG, "a", buffering=1) as sink:
                for rec, (path, index, A) in zip(records, batch):
                    sink.write(
                        json.dumps(dict(rec, trial=trial.number, **params)) + "\n"
                    )

        scores.extend(r["score"] for r in records)
        seen.extend(A for _, _, A in batch)
        seconds += sum(r["seconds"] for r in records)

        if step < len(BATCHES):
            trial.report(hc.aggregate(scores, seen, WEIGHTING), step)
            if trial.should_prune():
                raise optuna.TrialPruned()

    trial.set_user_attr("seconds_total", seconds)
    return hc.aggregate(scores, seen, WEIGHTING)


def stratified_batches(data_dir, n_batches):
    """Training graphs split into batches that each span every graph family.

    Same construction as ``hc.load_graph_batches``, but keeping the (path,
    index) of each graph as well as the matrix, because ``islands()`` reads the
    pickle itself rather than taking an array.
    """
    entries = list(hc.iter_graphs(hc.get_all_files(dir=data_dir)))
    batches = [[] for _ in range(max(1, n_batches))]

    families = {}
    for path, index, A in entries:
        families.setdefault(os.path.basename(path), []).append((path, index, A))

    i = 0
    for _, items in families.items():
        for item in items:
            batches[i % len(batches)].append(item)
            i += 1

    return [b for b in batches if b]


if __name__ == "__main__":
    cfg = hc.parse_args("ga", default_trials=N_TRIALS, default_seed=SEED)

    # --variant is GA-specific, so it rides on the environment rather than
    # forcing a variant argument into every other search's CLI.
    VARIANT = os.environ.get("SYM_GA_VARIANT", "sgga")
    if VARIANT not in ("sgga", "ga"):
        raise SystemExit(f"SYM_GA_VARIANT must be 'sgga' or 'ga', got {VARIANT!r}")

    METRIC = cfg.metric
    WEIGHTING = cfg.weighting
    SEED = cfg.seed

    # The two variants are separate studies and separate artefacts: they share
    # the search space but not the optimum, and ga_cg's published parameters
    # must never be overwritten by an unguided search.
    cfg.method = "ga_cg" if VARIANT == "sgga" else "ga"
    cfg.output_dir = cfg.output_dir.replace(
        os.sep + "ga_hyperopt", os.sep + f"{cfg.method}_hyperopt"
    )
    # parse_args builds both names from the method string "ga", so without this
    # the two variants would share one study and one output directory and the
    # second search would silently overwrite the first.
    cfg.study_name = cfg.study_name.replace("ga_optimization", f"{cfg.method}_optimization")

    BATCHES = stratified_batches(cfg.data_dir, cfg.prune_batches)
    GRAPH_WORKERS = cfg.graph_workers
    if GRAPH_WORKERS > 1:
        # Each graph opens an island pool of ISLANDS workers, so the graph-level
        # concurrency that fits in the allocation is cores // ISLANDS.
        GRAPH_WORKERS = max(1, GRAPH_WORKERS // ISLANDS)

    os.makedirs(cfg.output_dir, exist_ok=True)
    TRIAL_LOG = os.path.join(cfg.output_dir, "per_graph.jsonl")

    # With a port set, this process stops evaluating anything itself and becomes
    # the leader of a queue the pbsdsh-launched workers pull from. The queue is
    # opened before the workers are given time to connect, and they retry, so
    # the order of the two does not matter.
    DIST_WORKERS = int(os.environ.get("SYM_GA_DIST_WORKERS", "0"))
    if os.environ.get("SYM_GA_DIST_PORT"):
        import dist_pool

        DIST = dist_pool.DistPool(
            os.environ["SYM_GA_DIST_PORT"],
            dist_pool.job_authkey(),
            stall_timeout=float(os.environ.get("SYM_GA_DIST_STALL", "7200")),
        )

    print(f"==== {cfg.method} hyperparameter search ====")
    print(f"  variant   : {VARIANT}")
    print(f"  objective : {cfg.metric}")
    print(f"  weighting : {cfg.weighting}")
    print(f"  trials    : {cfg.trials}")
    print(f"  storage   : {cfg.storage or 'in-memory'}")
    print(f"  output    : {cfg.output_dir}")
    print(
        f"  graphs    : {sum(len(b) for b in BATCHES)} in {len(BATCHES)} batches of "
        f"{[len(b) for b in BATCHES]}"
    )
    if DIST is None:
        print(f"  workers   : {GRAPH_WORKERS} local graphs x {ISLANDS} islands")
    else:
        print(
            f"  workers   : distributed, {DIST_WORKERS or 'unknown'} remote x "
            f"{ISLANDS} islands, queue on {DIST.address}"
        )
    print(f"  pruner    : {cfg.pruner}")

    study = hc.build_study(cfg)
    enqueue_baseline(study)

    # cfg.trials is a total, not an increment: this search may be a
    # continuation resubmission into an existing journal. See
    # hyperopt_common.remaining_trials. The GA arms read it the same way the
    # other five searches do -- without this, every resubmission adds a full
    # budget and the adopted configuration comes from a search nobody
    # specified.
    todo = hc.remaining_trials(cfg, study)
    print(f"  trials    : {todo} remaining of {cfg.trials} target")

    try:
        study.optimize(objective, n_trials=todo, n_jobs=1, show_progress_bar=False)
    finally:
        if DIST is not None:
            # Generous: a sentinel nobody takes is discarded with the queue, but
            # a worker left without one survives the job and has to be killed by
            # PBS at walltime.
            DIST.stop(max(DIST_WORKERS, 64))

    hc.save_best(
        cfg,
        study,
        notes=(
            "Island count is held at 10, the submitted value: it is both an "
            "algorithm parameter and the worker-pool size, so varying it would "
            "confound search behaviour with the job's core footprint. Every "
            "other parameter of the islands model is searched, and for SGGA the "
            "guided-fitness normalisation and weight as well."
        ),
    )
    print("Optimization complete!")
