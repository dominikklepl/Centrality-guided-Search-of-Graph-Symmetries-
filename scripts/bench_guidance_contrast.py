"""Guided against unguided on the benchmark networks, on the graded distance.

On JAZZ an exact automorphism is reachable and the comparison is the exact-hit
rate. On PDZ and NETSCIENCE no configuration reaches one, so the comparison is
``twin_nodes_to_fix``, the distance to the nearest element of the twin subgroup.
That subgroup contains the identity, so a solution that freezes most of the graph
scores well without being near a non-trivial automorphism; runs are therefore
restricted to the feasible ones, ``F <= 0.25n``, before the variants are compared.

Writes results/bench_guidance_contrast.csv and tables/bench_guidance.tex.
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

lines = [
    r"\begin{table}[ht]",
    r"\caption{\label{tab:bench-guidance}Guided against unguided on the benchmark networks "
    r"where no configuration reaches an exact automorphism. The quantity is the distance to "
    r"the nearest element of the twin subgroup, over the runs satisfying $F \leq 0.25n$. A "
    r"negative rank-biserial correlation means the guided variant lands closer. Runs are the "
    r"feasible restarts of 20.}",
    r"\centering",
    r"\begin{tabular}{llrrrrr}",
    r"\toprule",
    r"Network & Variants & Runs & Median plain & Median guided & $r$ & $p$\\",
    r"\midrule",
]
for network in ["PDZ", "NETSCIENCE"]:
    for _, r in out[out.network == network].iterrows():
        if np.isnan(r.rank_biserial):
            cells = f"{int(r.runs_plain)}/{int(r.runs_guided)} & -- & -- & -- & --"
        else:
            cells = (f"{int(r.runs_plain)}/{int(r.runs_guided)} & {r.median_plain:.1f} & "
                     f"{r.median_guided:.1f} & ${r.rank_biserial:+.2f}$ & "
                     + ("$<0.001$" if r.p < 0.001 else f"${r.p:.3f}$"))
        lines.append(f"{network} & {r.plain} / {r.guided} & {cells}" + r"\\")
    if network == "PDZ":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
with open("tables/bench_guidance.tex", "w") as fh:
    fh.write("\n".join(lines))
print(out.round(3).to_string(index=False))
