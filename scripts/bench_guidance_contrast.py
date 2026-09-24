"""Guided against unguided on the benchmark networks, on the graded distance.

On JAZZ an exact automorphism is reachable and the comparison is the exact-hit
rate. On PDZ and NETSCIENCE no configuration reaches one, so the comparison is
``twin_nodes_to_fix``, the distance to the nearest element of the twin subgroup.
That subgroup contains the identity, so a solution that freezes most of the graph
scores well without being near a non-trivial automorphism; runs are therefore
restricted to the feasible ones, ``F <= 0.25n``, before the variants are compared.

Writes results/bench_guidance_contrast.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

PAIRS = [
    ("SA", "SGSA"), ("GA", "SGGA"), ("QSA", "SGQSA"),
    ("TS", "SGTS"), ("PSO", "SGPSO"), ("DE", "SGDE"),
]
NETWORKS = ["JAZZ", "PDZ", "NETSCIENCE"]
MIN_RUNS = 3

runs = pd.read_csv("results/bench_runs.csv")
name = {
    "annealing": "SA", "annealing_centrality": "SGSA", "GA": "GA", "GA-CG": "SGGA",
    "qsa": "QSA", "qsa_centrality": "SGQSA", "tabu": "TS", "tabu_hybrid": "SGTS",
    "pso": "PSO", "pso_centrality": "SGPSO", "de": "DE", "de_centrality": "SGDE",
}
runs["variant"] = runs.method.map(name)
runs = runs[runs.variant.notna()]
runs["feasible"] = runs.fixed_points <= 0.25 * runs.n

rows = []
for network in NETWORKS:
    sub = runs[(runs.network == network) & runs.feasible]
    for plain, guided in PAIRS:
        a = sub[sub.variant == plain]["twin_nodes_to_fix"].dropna()
        b = sub[sub.variant == guided]["twin_nodes_to_fix"].dropna()
        row = dict(network=network, plain=plain, guided=guided,
                   runs_plain=len(a), runs_guided=len(b),
                   median_plain=a.median() if len(a) else np.nan,
                   median_guided=b.median() if len(b) else np.nan)
        if len(a) >= MIN_RUNS and len(b) >= MIN_RUNS:
            u, p = mannwhitneyu(a, b)
            row["p"] = p
            row["rank_biserial"] = 1 - 2 * u / (len(a) * len(b))
        else:
            row["p"] = np.nan
            row["rank_biserial"] = np.nan
        rows.append(row)

out = pd.DataFrame(rows)
out.to_csv("results/bench_guidance_contrast.csv", index=False)

# The LaTeX is rendered from that CSV in ``analyse_bench.Rmd``, like every
# other table in the paper.
print(out.round(3).to_string(index=False))
