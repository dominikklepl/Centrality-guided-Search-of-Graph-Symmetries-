#!/usr/bin/env python3
"""Grid search over SGGA's guided-fitness scaling, on the training set.

SGGA cannot be tuned the way the other methods are: a 500-trial Optuna search
costs roughly five years at the measured per-graph times. What it *can* afford
is a small exhaustive grid over the one part of the objective the V2 analysis
implicates, evaluated exactly the way every other search evaluates -- one run
per training graph, scored by ``hyperopt_common.objective_score`` and averaged
by ``hyperopt_common.aggregate``. Nine configurations at one run each is about
26 core-hours per configuration, which is affordable where 500 trials is not.

Optuna is deliberately absent. With nine points and no continuous dimension a
sampler has nothing to sample; a grid enumerates the same space exactly and
leaves a per-graph record for the sensitivity table the manuscript needs
anyway.

**The grid.** ``Fitness.evaluate`` returns ``-mismatch - w*same_vertices``, and
the submitted code computes ``mismatch = mdiff / n*(n-1)/2``. Missing
parentheses make that ``(mdiff/n)(n-1)/2``, which grows like n^2, so the share
of the objective owned by the centrality term collapses with graph size.
Measured over random permutations on the training graphs:

    norm         w |   n=20     n=50    n=100
    published   10 |  21.85%    4.38%    1.27%     <- the submitted configuration
    published    3 |   7.82%    1.35%    0.38%
    published    1 |   2.75%    0.45%    0.13%
    published  0.3 |   0.83%    0.14%    0.04%
    pairs      0.3 |  ~45%     ~46%     ~49%
    pairs      0.1 |  20.41%   21.17%   23.95%
    pairs     0.03 |   7.1%     7.6%     8.6%
    pairs     0.01 |   2.47%    2.68%    3.05%
    (either)     0 |   0.00%    0.00%    0.00%

The two families are qualitatively different, which is the point of searching
both: under ``published`` the guidance strength is strongly size-dependent,
under ``pairs`` it is essentially flat in n. Unguided GA beats every guided
method on the smallest BA graphs in V1, exactly where ``published`` makes
guidance loudest, so whether a size-invariant weighting fixes that is an
empirical question the grid answers rather than assumes.

``w=0`` is the same configuration under either normalisation and appears once.
It is not "SGGA without guidance": the centrality-biased mutation operator is
untouched, so it isolates the fitness channel from the mutation channel.

Everything else -- population size, island count, crossover and mutation
probabilities, generations per migration, elite size, stagnation limits --
stays at the submitted values for both GA and SGGA, so the two variants still
differ only in guidance.

Usage:

    python scripts/hyperopt_ga.py --config-index 0        # one grid point
    python scripts/hyperopt_ga.py --collect               # pick the winner
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# (mismatch normalisation, guidance weight). Index into this list is what the
# PBS jobs pass, so the order is part of the interface: do not reorder it, only
# append.
GRID = [
    ("published", 10.0),  # the submitted configuration
    ("published", 3.0),
    ("published", 1.0),
    ("published", 0.3),
    ("pairs", 0.3),
    ("pairs", 0.1),
    ("pairs", 0.03),
    ("pairs", 0.01),
    ("published", 0.0),  # fitness guidance off; mutation guidance still on
]

DEFAULT_OUT = os.path.join(PROJECT_ROOT, "hyperparameters", "ga_hyperopt_sprime")


def tag_of(norm, weight):
    return f"{norm}_w{repr(weight).replace('.', 'p')}"


def run_graph(task):
    """One training graph, one run. Executes in a worker process."""
    path, index, seed, metric, variant = task
    try:
        import pickle

        from scripts import hyperopt_common as hc

        if variant == "sgga":
            from src.genetic_algorithm.genetic import islands
        else:
            from src.genetic_algorithm.genetic_nocg import islands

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
            "seed": seed,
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
            "seed": seed,
            "error": repr(exc),
        }


def evaluate_config(args):
    """Run every training graph once under one grid point."""
    norm, weight = GRID[args.config_index]

    # Must precede the first import of the fitness module, which reads both
    # knobs once at import time. Workers inherit them through fork, and through
    # the environment under spawn.
    os.environ["SYM_GA_MISMATCH_NORM"] = norm
    os.environ["SYM_GA_GUIDANCE_WEIGHT"] = repr(weight)

    from scripts import hyperopt_common as hc
    from src.genetic_algorithm.genetic import k as num_islands
    from src.utils.cluster import available_cores

    entries = list(hc.iter_graphs(hc.get_all_files(dir=args.data_dir)))
    workers = args.workers or max(1, available_cores() // num_islands)

    tag = tag_of(norm, weight)
    trial_dir = os.path.join(args.out_dir, "trials")
    os.makedirs(trial_dir, exist_ok=True)
    record_path = os.path.join(trial_dir, f"{tag}.jsonl")

    done = {}
    if os.path.exists(record_path):
        with open(record_path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    if "error" not in rec:
                        done[(rec["path"], rec["index"])] = rec
        print(f"resuming {tag}: {len(done)}/{len(entries)} graphs already scored")

    tasks = []
    for path, index, _ in entries:
        key = (os.path.relpath(path, PROJECT_ROOT), index)
        if key in done:
            continue
        # Seed depends on the graph but not on the grid point, so the whole
        # grid sees the same initial populations and the comparison is paired.
        # crc32, not hash(): str.__hash__ is salted per process unless
        # PYTHONHASHSEED is pinned, which would make the seeds unreproducible
        # across jobs and therefore unpair the grid.
        seed = 42 + 1000 * index + zlib.crc32(key[0].encode()) % 977
        tasks.append((path, index, seed, args.metric, args.variant))

    print(
        f"config {args.config_index} = {tag}  metric={args.metric} "
        f"weighting={args.weighting} workers={workers} pending={len(tasks)}"
    )

    if tasks:
        with open(record_path, "a", buffering=1) as sink, ProcessPoolExecutor(
            max_workers=workers
        ) as pool:
            futures = [pool.submit(run_graph, task) for task in tasks]
            for i, future in enumerate(as_completed(futures), 1):
                rec = future.result()
                sink.write(json.dumps(rec) + "\n")
                if "error" not in rec:
                    done[(rec["path"], rec["index"])] = rec
                if i % 5 == 0 or i == len(tasks):
                    print(f"  {i}/{len(tasks)} graphs done", flush=True)

    ordered, graphs = [], []
    for path, index, A in entries:
        rec = done.get((os.path.relpath(path, PROJECT_ROOT), index))
        if rec is None:
            print(f"WARNING: no score for {path}#{index}; excluded from the mean")
            continue
        ordered.append(rec["score"])
        graphs.append(A)

    value = hc.aggregate(ordered, graphs, weighting=args.weighting)
    summary = {
        "config_index": args.config_index,
        "mismatch_norm": norm,
        "guidance_weight": weight,
        "variant": args.variant,
        "metric": args.metric,
        "weighting": args.weighting,
        "n_graphs": len(ordered),
        "value": value,
        "seconds_total": sum(r["seconds"] for r in done.values() if "seconds" in r),
    }
    with open(os.path.join(trial_dir, f"{tag}.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


def collect(args):
    """Pick the winning grid point and write best_params.pkl."""
    import pickle

    trial_dir = os.path.join(args.out_dir, "trials")
    summaries = []
    for norm, weight in GRID:
        path = os.path.join(trial_dir, f"{tag_of(norm, weight)}.json")
        if not os.path.exists(path):
            print(f"missing: {tag_of(norm, weight)}")
            continue
        with open(path) as fh:
            summaries.append(json.load(fh))

    if not summaries:
        raise SystemExit("no completed grid points")

    complete = [s for s in summaries if s["n_graphs"] == max(s["n_graphs"] for s in summaries)]
    if len(complete) != len(summaries):
        print(
            f"WARNING: {len(summaries) - len(complete)} grid points scored fewer "
            "graphs than the best-covered one and are excluded -- the mean is "
            "not comparable across different graph subsets"
        )

    complete.sort(key=lambda s: s["value"])
    print(f"{'norm':<12}{'weight':>8}{'value':>12}{'graphs':>8}")
    for s in complete:
        print(
            f"{s['mismatch_norm']:<12}{s['guidance_weight']:>8}"
            f"{s['value']:>12.6f}{s['n_graphs']:>8}"
        )

    best = complete[0]
    os.makedirs(args.out_dir, exist_ok=True)
    params = {
        "SYM_GA_MISMATCH_NORM": best["mismatch_norm"],
        "SYM_GA_GUIDANCE_WEIGHT": best["guidance_weight"],
    }
    with open(os.path.join(args.out_dir, "best_params.pkl"), "wb") as fh:
        pickle.dump(params, fh)
    with open(os.path.join(args.out_dir, "search_info.json"), "w") as fh:
        json.dump(
            {
                "method": "ga_cg",
                "search": "exhaustive grid",
                "metric": best["metric"],
                "weighting": best["weighting"],
                "runs_per_graph": 1,
                "best_value": best["value"],
                "best_params": params,
                "grid": [
                    {"mismatch_norm": s["mismatch_norm"],
                     "guidance_weight": s["guidance_weight"],
                     "value": s["value"]}
                    for s in complete
                ],
                "notes": (
                    "Population size, island count, crossover and mutation "
                    "probabilities, generations per migration, elite size and "
                    "stagnation limits are held at the submitted values for "
                    "both GA and SGGA, so the variants still differ only in "
                    "guidance."
                ),
            },
            fh,
            indent=2,
        )
    print(f"\nbest: {params} -> {args.out_dir}/best_params.pkl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-index", type=int, help=f"0..{len(GRID) - 1}")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--variant", choices=("sgga", "ga"), default="sgga")
    parser.add_argument("--metric", choices=("s", "sprime", "sprime_rel"), default="sprime")
    parser.add_argument("--weighting", choices=("graph", "nodes", "pairs"), default="pairs")
    parser.add_argument("--data-dir", default="data/training/")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    if args.collect:
        collect(args)
    elif args.config_index is not None:
        if not 0 <= args.config_index < len(GRID):
            parser.error(f"--config-index must be in [0, {len(GRID)})")
        evaluate_config(args)
    else:
        parser.error("pass --config-index or --collect")


if __name__ == "__main__":
    main()
