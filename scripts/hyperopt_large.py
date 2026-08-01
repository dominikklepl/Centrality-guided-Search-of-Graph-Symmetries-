#!/usr/bin/env python3
"""Large-graph tuning under a wall-clock budget (R4.4, task compute-06).

The adopted configurations were tuned on graphs of at most 100 nodes and scored
on a test set of the same sizes. The scalability experiment operates in a
different regime entirely -- n = 200 to 2000, and a fixed 15-minute wall budget
per graph rather than a tuned iteration count -- so there is no reason to expect
the same parameters to be right there, and two of them demonstrably are not:
BASIN's embedding dimension is an absolute 4531, and every budget knob was
chosen against a per-iteration cost that grows by two orders of magnitude across
this range.

This searches a second configuration per method for that regime. Three
departures from `hyperopt_*.py`, each forced by the budget:

1. **The objective is what the method achieves inside B seconds**, not what it
   achieves at a tuned iteration count. `probe_scalability._run_budgeted` is the
   objective function: it ramps the budget knob until a rung costs a measurable
   slice of B, fills the remainder, and restarts with fresh seeds until B is
   spent. Reusing it rather than reimplementing it means the search optimises
   the exact procedure the experiment runs.

2. **Budget knobs are not searched.** `iterations`, `max_iter`, BASIN's step
   count and the GA's stagnation limit are selected at runtime by that ramp,
   per graph, from measured wall time -- which is strictly better than one
   tuned constant spanning a 10x range in n. Searching them as well would let
   the tuner request an iteration count that cannot finish, and warm-starting
   them from the n <= 100 pickle would be worse than useless (tabu's tuned
   19458 iterations is unreachable at n = 1000 inside the budget). What is
   searched is the *shape*: tenure ratios, temperatures, penalty weights,
   population sizes, guidance strengths.

3. **The objective is normalised by chance level.** Sizes span 200 to 1000 and
   two families, so raw S' differs by more between cells than between
   configurations, and a macro-average of it would be decided by whichever cell
   happens to score highest. Dividing by the graph's own random-permutation S'
   puts every cell on the same scale and expresses the objective in the units
   the manuscript argues in. It also gives failures a principled value: a
   configuration that cannot return an answer inside the budget scores 1.0, the
   same as chance, which is what it is worth.

Warm start: the adopted parameters are enqueued as the first trial, restricted
to the keys this search actually varies. TPE therefore begins from the known-good
small-n configuration rather than from a random draw, which is what makes a
100-trial budget sufficient over a 3-6 dimensional space.

The training corpus must be disjoint from `data/scalability/`, which is the
compute-06 test set -- tuning on it would contaminate the R4.4 result. Generate
one with a different seed:

    python scripts/probe_scalability.py --generate-only \\
        --data-dir data/scalability_train --seed 7 --per-type 2 \\
        --sizes 200,500,1000 --densities 0.15 --families ER,LRM_ER_rewired \\
        --rewiring 2

Then, per method:

    python scripts/hyperopt_large.py --method tabu --trials 100 --budget 300 \\
        --storage runs/optuna/large_tabu.journal
"""

import argparse
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "scripts"))

import probe_scalability as probe  # noqa: E402
import hyperopt_common as hc  # noqa: E402

CENTRALITIES = ["eigenvector", "betweenness", "degree", "clustering"]

#: Random permutations averaged for the chance-level denominator. Far below
#: `hyperopt_common.BASELINE_SAMPLES`: this is a normalising constant, not a
#: quantity the search has to resolve, and at n = 1000 each sample is an O(n^2)
#: difference over a million entries.
BASELINE_SAMPLES = 25


# --------------------------------------------------------------------------
# search spaces -- shape parameters only, budget knobs excluded by design
# --------------------------------------------------------------------------

def _centrality_arm(trial, prefix=""):
    """The guidance parameters shared by the centrality-guided arms."""
    return {
        f"{prefix}centrality_type": trial.suggest_categorical(
            f"{prefix}centrality_type", CENTRALITIES),
        f"{prefix}centrality_weight": trial.suggest_float(
            f"{prefix}centrality_weight", 1e-3, 3.0, log=True),
        f"{prefix}centrality_division_constant": trial.suggest_float(
            f"{prefix}centrality_division_constant", 1e-4, 1.0, log=True),
    }


def _space_annealing(trial):
    return {"temp": trial.suggest_float("temp", 1e-6, 1e-1, log=True)}


def _space_annealing_centrality(trial):
    return {
        "temp": trial.suggest_float("temp", 1e-6, 1e-1, log=True),
        "division_constant": trial.suggest_float("division_constant", 0.01, 1.0),
        "probability_constant": trial.suggest_float(
            "probability_constant", 1e-4, 1.0, log=True),
    }


def _space_qsa(trial):
    return {
        "c": trial.suggest_float("c", 1.0, 30.0),
        "init_method": trial.suggest_categorical(
            "init_method", ["barycenter", "random"]),
    }


def _space_basin(trial):
    # `m` as a ratio of n, not an absolute. The adopted 4531 was tuned where it
    # exceeded n by a factor of 45; carried to n = 2000 it would be a 2000x4531
    # embedding optimised by autograd, which is the single most likely reason
    # BASIN is expensive at scale. `m_is_ratio` switches the adapter to
    # interpret it relatively.
    return {
        "m_is_ratio": True,
        "m": trial.suggest_float("m_ratio", 0.05, 5.0, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True),
        "fixed_point_penalty_weight": trial.suggest_float(
            "fixed_point_penalty_weight", 1e-2, 1e3, log=True),
        "beta": trial.suggest_float("beta", 1e-2, 50.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
    }


def _space_tabu(trial):
    return {
        "tenure_lo_ratio": trial.suggest_float("tenure_lo_ratio", 0.1, 1.5),
        "tenure_span": trial.suggest_float("tenure_span", 0.0, 0.6),
    }


def _space_tabu_centrality(trial):
    # `guidance_mode` is pinned to "both" rather than searched, because "both"
    # nests the other two: candidate_fraction -> 1.0 recovers pure bias, and
    # bias_strength -> 0 recovers pure mask. Searching the categorical as well
    # would split the trial budget three ways over a question the continuous
    # parameters already answer -- and answer more informatively, since the
    # tuned values say *how much* of each channel is worth having.
    p = dict(_space_tabu(trial))
    p.update({
        "guidance_mode": "both",
        "centrality_type": trial.suggest_categorical(
            "centrality_type", CENTRALITIES),
        "beta": trial.suggest_float("beta", 1e-3, 1.0, log=True),
        "candidate_fraction": trial.suggest_float("candidate_fraction", 0.05, 1.0),
        "bias_strength": trial.suggest_float("bias_strength", 0.01, 3.0, log=True),
    })
    return p


def _space_pso(trial):
    return {
        "n_particles": trial.suggest_int("n_particles", 5, 100),
        "inertia_weight": trial.suggest_float("inertia_weight", 0.3, 1.0),
        "inertia_weight_final": trial.suggest_float("inertia_weight_final", 0.0, 0.9),
        "cognitive_weight": trial.suggest_float("cognitive_weight", 0.5, 3.0),
        "social_weight": trial.suggest_float("social_weight", 0.5, 3.0),
        "v_max": trial.suggest_float("v_max", 0.05, 1.0),
    }


def _space_pso_centrality(trial):
    p = dict(_space_pso(trial))
    p.update(_centrality_arm(trial))
    return p


def _space_de(trial):
    return {
        "pop_size": trial.suggest_int("pop_size", 10, 100),
        "F": trial.suggest_float("F", 0.1, 2.0),
        "CR": trial.suggest_float("CR", 0.1, 1.0),
    }


def _space_de_centrality(trial):
    p = dict(_space_de(trial))
    p.update(_centrality_arm(trial))
    return p


SPACES = {
    "annealing": _space_annealing,
    "annealing_centrality": _space_annealing_centrality,
    "qsa": _space_qsa,
    "basin": _space_basin,
    "tabu": _space_tabu,
    "tabu_centrality": _space_tabu_centrality,
    "pso": _space_pso,
    "pso_centrality": _space_pso_centrality,
    "de": _space_de,
    "de_centrality": _space_de_centrality,
}

class _NameRecorder:
    """A stand-in trial that records which parameters a space suggests.

    The enqueued warm start has to be keyed by *Optuna* parameter names, which
    are not always the keys the optimiser takes (BASIN suggests `m_ratio` and
    passes it as `m`) and never include the constants a space pins without
    suggesting (`guidance_mode`, `m_is_ratio`). Reading the names off the space
    itself keeps the two in step: adding a parameter to a space cannot leave a
    stale hand-maintained list behind.
    """

    def __init__(self):
        self.names = []

    def _record(self, name, first, *_a, **_k):
        self.names.append(name)
        return first

    def suggest_float(self, name, low, high, **_k):
        return self._record(name, low)

    def suggest_int(self, name, low, high, **_k):
        return self._record(name, low)

    def suggest_categorical(self, name, choices):
        return self._record(name, choices[0])


def suggested_names(method):
    """Optuna parameter names the given method's space suggests."""
    rec = _NameRecorder()
    SPACES[method](rec)
    return set(rec.names)


#: Parameters whose meaning differs between the two regimes, so the adopted
#: value must not be carried over even though the name survives. BASIN's `m` is
#: absolute in the small-n pickle (4531) and a ratio of n here; enqueuing 4531
#: would request a 4531x embedding of every graph. Optuna samples what an
#: enqueued trial omits, which is the wanted behaviour.
WARM_START_EXCLUDE = {"basin": {"m_ratio"}}


def warm_start(method):
    """The adopted configuration, restricted to what this search varies.

    Budget knobs are dropped for free: they are exactly the keys the spaces
    deliberately do not suggest, and `enqueue_trial` would reject them anyway.
    """
    names = suggested_names(method) - WARM_START_EXCLUDE.get(method, set())
    return {k: v for k, v in probe._params(method).items() if k in names}


# --------------------------------------------------------------------------
# objective
# --------------------------------------------------------------------------

def chance_level(A, samples=BASELINE_SAMPLES):
    """Expected S' of a uniformly random permutation, seeded by graph content.

    The same construction as `hyperopt_common.random_baseline_sprime`, repeated
    here only to take the smaller sample count; keeping the content-derived seed
    means a given graph gets the same denominator in every process and every run.
    """
    key = hc.graph_key(A)
    rng = np.random.default_rng(int(key[:16], 16) % (2 ** 63))
    n = A.shape[0]
    full = n * (n - 1)
    total = 0.0
    for _ in range(samples):
        perm = rng.permutation(n)
        D = float(np.sum((A - A[perm][:, perm]) ** 2))
        F = int(np.sum(perm == np.arange(n)))
        total += D / (full - F * (F - 1))
    return total / samples


class _Args:
    """The attribute bag `probe.run_task` reads, built per trial."""

    def __init__(self, budget, seed, steps, params_json, timeout):
        self.budget = budget
        self.seed = seed
        self.steps = steps
        self.params_json = params_json
        self.timeout = timeout
        self.knob = 0


def evaluate(method, files, baselines, params, cfg):
    """One configuration, every training graph, in parallel. Returns per-graph
    objective values in `files` order."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                     dir=cfg.tmpdir) as fh:
        json.dump(params, fh)
        params_json = fh.name
    args = _Args(cfg.budget, cfg.seed, cfg.steps, params_json,
                 timeout=int(2 * cfg.budget))
    env = probe._child_env()
    budget = probe._CoreBudget(cfg.workers)
    tasks = [(p, i, t, n, d, method) for (p, i, t, n, d) in files]

    values = [1.0] * len(tasks)
    try:
        with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
            futures = {pool.submit(probe.run_task, t, args, env, budget): k
                       for k, t in enumerate(tasks)}
            for fut in as_completed(futures):
                k = futures[fut]
                row = fut.result()
                if row["status"] != "ok" or row["sprime"] in ("", None):
                    # A timeout, an OOM or a crash is a real property of the
                    # configuration at this n, not a missing measurement, so it
                    # scores as chance rather than being dropped -- dropping it
                    # would reward configurations that fail on the hard cells.
                    continue
                values[k] = float(row["sprime"]) / baselines[k]
    finally:
        os.unlink(params_json)
    return values


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", required=True, choices=sorted(SPACES))
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--budget", type=int, default=300,
                    help="wall-clock seconds per (configuration, graph). The "
                         "scalability experiment uses 900; tuning at 300 keeps "
                         "a 100-trial search inside a day and is a stated "
                         "assumption, not a free choice -- a configuration "
                         "optimal at 300s need not be optimal at 900s.")
    ap.add_argument("--data-dir", default="data/scalability_train")
    ap.add_argument("--sizes", default="200,500,1000")
    ap.add_argument("--densities", default="0.15")
    ap.add_argument("--families", default="ER,LRM_ER_rewired")
    ap.add_argument("--rewiring", type=int, default=2)
    ap.add_argument("--per-type", type=int, default=2)
    ap.add_argument("--corpus-seed", type=int, default=7,
                    help="seed of the training corpus. Must differ from the "
                         "scalability corpus seed (42) so the two are disjoint.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--storage", default=None)
    ap.add_argument("--study-name", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-warm-start", action="store_true")
    cfg = ap.parse_args()

    from src.utils.cluster import available_cores
    cfg.workers = cfg.workers or available_cores()
    cfg.tmpdir = os.path.join(PROJECT_ROOT, "runs", "tmp")
    os.makedirs(cfg.tmpdir, exist_ok=True)

    files = probe.generate_corpus(
        [int(x) for x in cfg.sizes.split(",")],
        [float(x) for x in cfg.densities.split(",")],
        cfg.per_type, cfg.corpus_seed,
        os.path.join(PROJECT_ROOT, cfg.data_dir),
        families=[f.strip() for f in cfg.families.split(",") if f.strip()],
        rewiring=cfg.rewiring)

    out_dir = cfg.out_dir or os.path.join(
        PROJECT_ROOT, "hyperparameters", f"{cfg.method}_hyperopt_large")
    study_name = cfg.study_name or f"{cfg.method}_optimization_large"

    print("==== large-graph hyperparameter search ====")
    print(f"  method    : {cfg.method}")
    print(f"  budget    : {cfg.budget}s wall clock per (config, graph)")
    print(f"  corpus    : {len(files)} graphs from {cfg.data_dir} (seed {cfg.corpus_seed})")
    print(f"  trials    : {cfg.trials}")
    print(f"  workers   : {cfg.workers}")
    print(f"  output    : {out_dir}")
    print(f"  objective : S' / chance-level S', averaged over graphs", flush=True)

    print("computing chance levels ...", flush=True)
    baselines = []
    import pickle
    for path, idx, _, _, _ in files:
        with open(path, "rb") as fh:
            A = np.asarray(pickle.load(fh)[idx], dtype=float)
        baselines.append(chance_level(A))
    print(f"  chance S' ranges {min(baselines):.4f} .. {max(baselines):.4f}",
          flush=True)

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=study_name,
        storage=hc.build_storage(cfg.storage),
        direction="minimize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=cfg.seed),
        # No pruner: with a dozen graphs evaluated concurrently there is no
        # cheap prefix to prune on, and every trial costs one budget window
        # whatever happens.
        pruner=optuna.pruners.NopPruner(),
    )

    if not cfg.no_warm_start and not study.trials:
        ws = warm_start(cfg.method)
        if ws:
            study.enqueue_trial(ws)
            print(f"  warm start: {ws}", flush=True)

    def objective(trial):
        params = SPACES[cfg.method](trial)
        t0 = time.time()
        values = evaluate(cfg.method, files, baselines, params, cfg)
        value = float(np.mean(values))
        trial.set_user_attr("resolved_params", params)
        trial.set_user_attr("per_graph", values)
        trial.set_user_attr("failures", int(sum(1 for v in values if v >= 1.0)))
        print(f"  trial {trial.number:3d}  {value:.4f}  "
              f"({sum(1 for v in values if v >= 1.0)} failed)  "
              f"{time.time() - t0:.0f}s", flush=True)
        return value

    study.optimize(objective, n_trials=cfg.trials, n_jobs=1)

    os.makedirs(out_dir, exist_ok=True)
    best = study.best_trial
    resolved = best.user_attrs.get("resolved_params", study.best_params)
    with open(os.path.join(out_dir, "best_params.pkl"), "wb") as fh:
        pickle.dump(resolved, fh)
    with open(os.path.join(out_dir, "search_info.json"), "w") as fh:
        json.dump({
            "method": cfg.method,
            "regime": "large",
            "budget_seconds": cfg.budget,
            "objective": "sprime_over_chance",
            "corpus": cfg.data_dir,
            "corpus_seed": cfg.corpus_seed,
            "sizes": cfg.sizes,
            "families": cfg.families,
            "best_value": best.value,
            "best_params": study.best_params,
            "resolved_params": resolved,
            "per_graph": best.user_attrs.get("per_graph"),
            "n_trials": len(study.trials),
            "seed": cfg.seed,
        }, fh, indent=2)
    print(f"best {best.value:.4f} -> {out_dir}/best_params.pkl")
    for k, v in sorted(study.best_params.items()):
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
