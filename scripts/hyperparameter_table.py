#!/usr/bin/env python3
"""The adopted V2 configuration of every reported method, as a table.

Reviewer 2 asked for "a complete list of tuned hyperparameters" and could not find
one in the submitted appendix. The parameters live in
``hyperparameters/{method}_hyperopt/best_params.pkl`` -- which is what the runners
actually load -- so the table is generated from those pickles rather than typed,
and re-running this after a retune cannot leave the paper stale.

Writes ``results/hyperparameters.csv`` (one row per method x parameter),
``results/hyperparameter_searches.csv`` (one row per search: budget, metric,
weighting, feasibility handling, best value). The LaTeX is rendered from those
CSVs in ``analyse.Rmd``, like every other table in the paper.

The search budget is reported as trials consumed = COMPLETE + PRUNED + FAIL,
which is how ``remaining_trials()`` counts it, so a search that pruned 396 of 500
reports 500 and not 104: the pruner spent the budget either way.
"""

import json
import pickle
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HP = ROOT / "hyperparameters"

# Reported variants only. BASIN's guided variant is not among them: the adopted
# configuration sets its centrality loss weight to zero, so it is plain BASIN
# under another name and tabulating it would invent a method. The remaining
# unreported variants (static SGTS, SGSA-A) are left out for the same reason --
# a row in this table reads as a reported result.
NAMES = {
    "sa": "SA", "sa_centrality": "SGSA",
    "ga": "GA", "ga_cg": "SGGA",
    "tabu": "TS", "tabu_hybrid": "SGTS",
    "qsa": "QSA", "qsa_centrality": "SGQSA",
    "basin": "BASIN",
    "pso": "PSO", "pso_centrality": "SGPSO",
    "de": "DE", "de_centrality": "SGDE",
}

# Weight dicts and arm lists are structure, not scalars; they are flattened rather
# than printed as a Python repr, which does not survive LaTeX.
def flatten(value, prefix=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from flatten(v, f"{prefix}{k}.")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from flatten(v, f"{prefix}{i}.")
    else:
        yield prefix.rstrip("."), value


def fmt(v):
    if v is None:
        return "--"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def main():
    params, searches = [], []
    for key, nice in NAMES.items():
        d = HP / f"{key}_hyperopt"
        pkl, info = d / "best_params.pkl", d / "search_info.json"
        if not pkl.exists():
            print(f"missing: {pkl}")
            continue
        best = pickle.load(open(pkl, "rb"))
        for name, value in flatten(best if isinstance(best, dict) else {"value": best}):
            params.append({"method": nice, "key": key, "parameter": name,
                           "value": fmt(value)})
        if info.exists():
            j = json.loads(info.read_text())
            searches.append({
                "method": nice, "key": key,
                "trials": j.get("n_trials_total"),
                "complete": j.get("n_trials_complete"),
                "pruned": j.get("n_trials_pruned"),
                "metric": j.get("metric"), "weighting": j.get("weighting"),
                "feasibility": j.get("feasibility"),
                "collapse_fraction": j.get("collapse_fraction"),
                "best_value": j.get("best_value"),
                "best_is_feasible": j.get("best_is_feasible"),
                "seed": j.get("seed"),
            })

    p = pd.DataFrame(params)
    s = pd.DataFrame(searches).sort_values("method")
    (ROOT / "results").mkdir(exist_ok=True)
    p.to_csv(ROOT / "results/hyperparameters.csv", index=False)
    s.to_csv(ROOT / "results/hyperparameter_searches.csv", index=False)

    print(s.to_string(index=False))
    print(f"\n{len(p)} parameter rows over {p.method.nunique()} methods")


if __name__ == "__main__":
    main()
