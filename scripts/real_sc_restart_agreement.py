"""Between-restart agreement of the returned maps on the structural connectomes.

Guidance leaves S' essentially unchanged on the real data, so the quantity that
separates a guided variant from its unguided one is how much the restarts of a
single subject agree with each other. Agreement is the fraction of the n nodes
that two restarts send to the same image, averaged over all restart pairs of a
subject and then over subjects.

Writes results/real_sc_restart_agreement.csv.
"""
import itertools
import os
import re

import numpy as np
import pandas as pd

BASE = "solutions_real_v2"
DENSITIES = [5, 10, 15, 40]
PAIRS = [
    ("SA", "annealing", "SGSA", "annealing_centrality"),
    ("GA", "GA", "SGGA", "GA-CG"),
    ("QSA", "qsa", "SGQSA", "qsa_centrality"),
    ("TS", "tabu", "SGTS", "tabu_hybrid"),
]


def load(method, density):
    path = os.path.join(BASE, method, "SC", "Permutations")
    out = {}
    for fname in os.listdir(path):
        m = re.search(r"density(\d+)_sim(\d+)\.csv$", fname)
        if not m or int(m.group(1)) != density:
            continue
        df = pd.read_csv(os.path.join(path, fname))
        cols = [c for c in df.columns if c.startswith("Node_")]
        out[int(m.group(2))] = df[cols].to_numpy(int)
    return out


def agreement(P):
    if len(P) < 2:
        return np.nan
    return float(np.mean([np.mean(P[i] == P[j]) for i, j in itertools.combinations(range(len(P)), 2)]))


rows = []
for label_u, dir_u, label_g, dir_g in PAIRS:
    for density in DENSITIES:
        U, G = load(dir_u, density), load(dir_g, density)
        subjects = sorted(set(U) & set(G))
        rows.append(
            dict(
                density=density,
                unguided=label_u,
                guided=label_g,
                subjects=len(subjects),
                restarts=int(np.median([len(U[s]) for s in subjects])),
                agreement_unguided=np.nanmean([agreement(U[s]) for s in subjects]),
                agreement_guided=np.nanmean([agreement(G[s]) for s in subjects]),
            )
        )

out = pd.DataFrame(rows)
out.to_csv("results/real_sc_restart_agreement.csv", index=False)

# The LaTeX is rendered from that CSV in ``analyse_real.Rmd``, like every
# other table in the paper.
print(out.round(3).to_string(index=False))
