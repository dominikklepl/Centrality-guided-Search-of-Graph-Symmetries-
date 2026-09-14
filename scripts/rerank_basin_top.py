#!/usr/bin/env python3
"""Re-rank a BASIN search's best trials on fresh seeds before adopting one.

A 500-trial search selects on one evaluation of each configuration, at one
seed. That is fine when the response surface has slope at the top; it is not
when it has a plateau. Measured on the two V2 BASIN journals: the top ten
trials span 1.3% in value for the plain arm and 0.9% for the guided one,
while the same configuration re-evaluated at a different seed moves by more
than that. So `study.best_trial` is a draw from the plateau, not its argmin,
and the adopted configuration is chosen by noise.

This script closes that gap the cheap way: take the top-k feasible completed
trials, re-evaluate each on the whole training corpus at several seeds, and
pickle the one with the lowest mean. `evaluate_graph`'s seed is a free axis --
it is a plain argument, threaded through `BASIN(seed=...)` and
`multi_restart(seed=...)` -- so nothing about the search has to change for the
re-ranking to be a legitimate second look.

Two rules, both of which exist so this is a *selection* step and not a second
search:

* The candidate set comes from the journal, never from anything measured
  here. k is declared on the command line and the trials are taken in the
  journal's own value order.
* Feasibility is re-checked at every seed. A configuration that stays
  clear of the fixed-point collapse at seed 42 and collapses at 43 is not
  feasible; the search simply never asked it twice.

    python scripts/rerank_basin_top.py basin --metric sprime \
        --storage runs/optuna/basin_sprime_graph.journal --top-k 10 --seeds 5

Without `--write` it reports the ranking and touches nothing.
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_SCRIPTS_DIR)
sys.path.append(os.path.dirname(_SCRIPTS_DIR))

import hyperopt_common as hc  # noqa: E402
import hyperopt_basin as hb  # noqa: E402


def _own_args(argv):
    """Split this script's flags off before hc.parse_args sees the rest."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--write", action="store_true",
                    help="overwrite best_params.pkl with the re-ranked winner")
    own, rest = ap.parse_known_args(argv)
    return own, rest


def evaluate(params, graphs, seed, cfg):
    """One configuration at one seed: the trial value the search would report."""
    tasks = [(A, params, cfg.metric, hb.MAX_ITER, seed, hb.USE_GPU)
             for A in graphs]
    results = hc.map_graphs(hb.evaluate_graph, tasks, cfg.graph_workers)
    value, constraints, stats = hc.fold_results(
        results, graphs, cfg.weighting, cfg.feasibility)
    return value, constraints[0], stats["n_collapsed"]


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        sys.exit("usage: rerank_basin_top.py METHOD --storage PATH "
                 "[--top-k K] [--seeds S] [--write]")

    method = sys.argv[1]
    own, rest = _own_args(sys.argv[2:])
    sys.argv = [sys.argv[0]] + rest
    cfg = hc.parse_args(method)

    if cfg.storage is None:
        sys.exit("--storage is required: there is nothing to re-rank otherwise")

    study = hc.build_study(cfg)
    complete = [t for t in study.trials
                if t.state.name == "COMPLETE" and t.value is not None]
    feasible = [t for t in complete if hc.is_feasible(t)]
    pool = feasible if cfg.feasibility == "constraint" else complete
    if not pool:
        sys.exit("no feasible completed trials -- nothing to re-rank")

    candidates = sorted(pool, key=lambda t: (t.value, t.number))[:own.top_k]
    graphs = [A for b in hc.load_graph_batches(dir=cfg.data_dir,
                                               n_batches=1) for A in b]
    seeds = [cfg.seed + i for i in range(own.seeds)]

    print(f"==== {cfg.method} top-{own.top_k} re-rank ====")
    print(f"  journal   : {cfg.storage}")
    print(f"  trials    : {len(complete)} complete, {len(feasible)} feasible")
    print(f"  candidates: {[t.number for t in candidates]}")
    print(f"  values    : {[round(t.value, 5) for t in candidates]}")
    print(f"  graphs    : {len(graphs)} x {len(seeds)} seeds {seeds}")
    print(f"  workers   : {cfg.graph_workers}")
    print(f"  budget    : max_iter {hb.MAX_ITER}, n_runs {hb.RUNS}")

    rows = []
    for trial in candidates:
        params = trial.user_attrs.get("resolved_params", trial.params)
        per_seed, viol, collapsed = [], [], []
        t0 = time.time()
        for seed in seeds:
            v, mx, nc = evaluate(params, graphs, seed, cfg)
            per_seed.append(v)
            viol.append(mx)
            collapsed.append(nc)
        row = {
            "trial": trial.number,
            "search_value": trial.value,
            "mean": float(np.mean(per_seed)),
            "std": float(np.std(per_seed)),
            "worst_seed": float(np.max(per_seed)),
            "per_seed": [float(v) for v in per_seed],
            "max_violation": float(np.max(viol)),
            "n_collapsed": [int(c) for c in collapsed],
            # Feasible means feasible at *every* seed. The search only ever saw
            # one, so a configuration can arrive here feasible and leave here
            # collapsing.
            "feasible": bool(np.max(viol) <= 0.0),
            "seconds": round(time.time() - t0, 1),
            "params": params,
        }
        rows.append(row)
        print(f"  trial {trial.number:>4}: search {trial.value:.5f} -> "
              f"mean {row['mean']:.5f} +- {row['std']:.5f} "
              f"(worst {row['worst_seed']:.5f}, feasible {row['feasible']}, "
              f"{row['seconds']:.0f}s)")

    admissible = [r for r in rows if r["feasible"]] or rows
    if not any(r["feasible"] for r in rows):
        print("WARNING: no candidate was feasible at every seed; ranking on "
              "the mean alone and the collapse must be reported.")
    ranked = sorted(admissible, key=lambda r: (r["mean"], r["trial"]))
    winner = ranked[0]
    journal_pick = min(rows, key=lambda r: (r["search_value"], r["trial"]))

    print(f"\n  journal pick : trial {journal_pick['trial']} "
          f"(mean {journal_pick['mean']:.5f})")
    print(f"  re-ranked    : trial {winner['trial']} "
          f"(mean {winner['mean']:.5f})")
    gain = journal_pick["mean"] - winner["mean"]
    print(f"  gain         : {gain:+.5f} "
          f"({100 * gain / journal_pick['mean']:+.2f}%)")

    info = {
        "method": cfg.method,
        "metric": cfg.metric,
        "weighting": cfg.weighting,
        "feasibility": cfg.feasibility,
        "storage": cfg.storage,
        "study_name": cfg.study_name,
        "top_k": own.top_k,
        "seeds": seeds,
        "n_graphs": len(graphs),
        "max_iter": hb.MAX_ITER,
        "n_runs": hb.RUNS,
        "journal_pick_trial": journal_pick["trial"],
        "selected_trial": winner["trial"],
        "selected_mean": winner["mean"],
        "candidates": rows,
        "written": bool(own.write),
    }
    os.makedirs(cfg.output_dir, exist_ok=True)
    with open(os.path.join(cfg.output_dir, "rerank_info.json"), "w") as fh:
        json.dump(info, fh, indent=2)

    if not own.write:
        print("\n--write not given: best_params.pkl untouched.")
        return

    path = os.path.join(cfg.output_dir, "best_params.pkl")
    with open(path, "wb") as fh:
        pickle.dump(winner["params"], fh)
    with open(os.path.join(cfg.output_dir, "README.md"), "a") as fh:
        fh.write(
            f"\n## Selection re-ranked on {len(seeds)} seeds\n\n"
            f"The journal's best trial ({journal_pick['trial']}) and the "
            f"adopted one ({winner['trial']}) were chosen from the top "
            f"{own.top_k} feasible trials by mean {cfg.metric} over seeds "
            f"{seeds} on all {len(graphs)} training graphs, because the top of "
            f"the search plateau is narrower than the seed-to-seed spread of a "
            f"single configuration. Means "
            f"{journal_pick['mean']:.5f} and {winner['mean']:.5f}. "
            f"See `rerank_info.json`.\n")
    print(f"\nRe-ranked parameters written to '{path}'")


if __name__ == "__main__":
    main()
