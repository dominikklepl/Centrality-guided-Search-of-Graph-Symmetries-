#!/usr/bin/env python3
"""What is discarded when the feasibility constraint rejects a configuration?

The tabu search's best *unconstrained* trial scored S' = 0.08884 against the
0.09215 of the configuration actually adopted, so the constraint appears to cost
3.6%. The obvious reviewer question is whether that 3.6% is a real sacrifice or
an artefact of the collapse -- a near-identity has small D and therefore small
S' too, so a configuration that collapses on a few graphs buys an apparent gain
it has not earned.

The trial value alone cannot answer this: the journal stores the fold over all
60 graphs, not the per-graph terms. This script re-runs both configurations on
the same graphs and decomposes the difference into the graphs the rejected
configuration collapsed and the graphs it did not. If the advantage lives
entirely on the collapsed graphs, nothing is being thrown away and the
constraint is free; if the rejected configuration is also better on the clean
graphs, the constraint has a genuine price and the paper should say so.

The primary run is on *training* data, which is where the selection happened and
where the question is therefore free of any leakage argument. `--data` allows the
same audit on the test set as an independent confirmation; note that this is a
diagnostic of a decision already made by the protocol, not an input to it -- the
adopted configuration does not change whatever this reports.

    python scripts/collapse_audit.py --journal runs/optuna/tabu_sprime_graph.journal
    python scripts/collapse_audit.py --journal ... --data data/test/ --out results/
"""
import argparse
import json
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, "scripts"))

import hyperopt_common as hc  # noqa: E402
import hyperopt_tabu as ht  # noqa: E402


def configs_from_journal(path, study_name):
    """The adopted feasible trial and the best infeasible one, from one journal."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = hc.build_storage(path)
    if study_name is None:
        study_name = optuna.get_all_study_summaries(storage=storage)[0].study_name
    study = optuna.load_study(study_name=study_name, storage=storage)

    complete = [t for t in study.trials
                if t.state.name == "COMPLETE" and t.value is not None]
    adopted, feasible = hc.best_feasible_trial(study)
    if not feasible:
        raise SystemExit("no feasible trial: the salvage path applies, not this audit")
    infeasible = sorted((t for t in complete if not hc.is_feasible(t)),
                        key=lambda t: t.value)
    if not infeasible:
        raise SystemExit("no infeasible trial: the constraint never bound, nothing "
                         "was discarded")
    return adopted, infeasible[0]


def run_config(trial, graphs, workers, metric):
    """Per-graph metrics for one trial's resolved configuration."""
    params = dict(trial.user_attrs["resolved_params"])
    tasks = [(A, params, metric) for A in graphs]
    perms = hc.map_graphs(_perm_of, tasks, workers)
    rows = []
    for A, perm in zip(graphs, perms):
        m = hc.symmetry_metrics(A, hc.perm_to_matrix(perm, A.shape[0]))
        m["violation"] = hc.collapse_violation(m["fixed_points"], m["n"], m["D"])
        rows.append(m)
    return params, rows


def _perm_of(A, params, metric):
    """`ht.evaluate_graph` without the scoring, so the caller gets everything."""
    common = dict(
        iterations=int(params["iterations"]),
        tenure_lo=params["tenure_lo_ratio"],
        tenure_hi=params["tenure_lo_ratio"] + params["tenure_span"],
        runs=ht.RUNS,
        seed=params["seed"],
        fp=ht.MAX_FIXED_POINTS,
        patience=params.get("patience"),
    )
    if "candidate_fraction" in params:
        from src.tabu.tabu_centrality import guided_tabu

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
        from src.tabu.tabu import robust_tabu

        best_state, _ = robust_tabu(A, **common)
    return best_state


def decompose(adopted_rows, rejected_rows, key="S_prime"):
    """Split the mean difference by whether the rejected run collapsed."""
    collapsed = [i for i, r in enumerate(rejected_rows) if r["violation"] > 0]
    clean = [i for i in range(len(rejected_rows)) if i not in set(collapsed)]

    def mean(rows, idx):
        return float(np.mean([rows[i][key] for i in idx])) if idx else float("nan")

    return {
        "n_graphs": len(rejected_rows),
        "n_collapsed": len(collapsed),
        "overall": {"adopted": mean(adopted_rows, range(len(adopted_rows))),
                    "rejected": mean(rejected_rows, range(len(rejected_rows)))},
        "on_collapsed": {"adopted": mean(adopted_rows, collapsed),
                         "rejected": mean(rejected_rows, collapsed)},
        "on_clean": {"adopted": mean(adopted_rows, clean),
                     "rejected": mean(rejected_rows, clean)},
        # The counterfactual the reviewer actually wants: what the rejected
        # configuration would have scored had it not been allowed to collapse
        # anywhere, approximated by substituting the adopted run on exactly the
        # graphs it collapsed. Every other graph is its own.
        "rejected_repaired": float(np.mean(
            [(adopted_rows if i in set(collapsed) else rejected_rows)[i][key]
             for i in range(len(rejected_rows))])),
        "collapsed_detail": [
            {"index": i, "n": rejected_rows[i]["n"],
             "F_rejected": rejected_rows[i]["fixed_points"],
             "F_adopted": adopted_rows[i]["fixed_points"],
             "D_rejected": rejected_rows[i]["D"], "D_adopted": adopted_rows[i]["D"],
             "sprime_rejected": rejected_rows[i]["S_prime"],
             "sprime_adopted": adopted_rows[i]["S_prime"]}
            for i in collapsed],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--journal", default="runs/optuna/tabu_sprime_graph.journal")
    ap.add_argument("--study-name", default=None)
    ap.add_argument("--data", default="data/training/")
    ap.add_argument("--metric", default="sprime")
    ap.add_argument("--workers", type=int, default=0)
    # The test corpus is ~70x the training one, so auditing it whole costs days
    # per configuration for a diagnostic. An even stride over the enumeration
    # order is deterministic and, because that order is grouped by family,
    # samples every type x size x density cell in proportion.
    ap.add_argument("--sample", type=int, default=0,
                    help="evaluate about this many graphs, evenly strided")
    ap.add_argument("--out", default=None, help="write the JSON report here")
    cfg = ap.parse_args()

    from src.utils.cluster import available_cores

    workers = cfg.workers or available_cores()
    adopted, rejected = configs_from_journal(cfg.journal, cfg.study_name)
    graphs = hc.load_graphs(dir=cfg.data)
    if cfg.sample and cfg.sample < len(graphs):
        stride = len(graphs) // cfg.sample
        graphs = graphs[::stride][: cfg.sample]
    print(f"{len(graphs)} graphs from {cfg.data}, {workers} workers")
    print(f"adopted  #{adopted.number} value {adopted.value:.5f} {adopted.params}")
    print(f"rejected #{rejected.number} value {rejected.value:.5f} {rejected.params}")

    a_params, a_rows = run_config(adopted, graphs, workers, cfg.metric)
    r_params, r_rows = run_config(rejected, graphs, workers, cfg.metric)
    rep = decompose(a_rows, r_rows)
    rep["data"] = cfg.data
    rep["adopted"] = {"trial": adopted.number, "params": adopted.params,
                      "search_value": adopted.value}
    rep["rejected"] = {"trial": rejected.number, "params": rejected.params,
                       "search_value": rejected.value}

    o, c, k = rep["overall"], rep["on_collapsed"], rep["on_clean"]
    print(f"\ncollapsed by the rejected config: {rep['n_collapsed']}/{rep['n_graphs']}")
    print(f"  mean S' overall     adopted {o['adopted']:.5f}  "
          f"rejected {o['rejected']:.5f}")
    print(f"  on collapsed graphs adopted {c['adopted']:.5f}  "
          f"rejected {c['rejected']:.5f}")
    print(f"  on clean graphs     adopted {k['adopted']:.5f}  "
          f"rejected {k['rejected']:.5f}   <-- the honest comparison")
    print(f"  rejected, repaired on its collapsed graphs: "
          f"{rep['rejected_repaired']:.5f}")
    for d in rep["collapsed_detail"]:
        print(f"    n={d['n']:3d}  F {d['F_adopted']:3d} -> {d['F_rejected']:3d}   "
              f"D {d['D_adopted']:7.1f} -> {d['D_rejected']:7.1f}   "
              f"S' {d['sprime_adopted']:.4f} -> {d['sprime_rejected']:.4f}")

    if cfg.out:
        os.makedirs(os.path.dirname(cfg.out) or ".", exist_ok=True)
        with open(cfg.out, "w") as fh:
            json.dump(rep, fh, indent=2)
        print(f"\nwrote {cfg.out}")


if __name__ == "__main__":
    main()
