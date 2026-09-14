"""Recovery of the planted symmetry, from the permutations already on disk.

Two solutions can carry the same S' and be very
different permutations, so a score table cannot say whether a method found *the*
symmetry the family was built around. Both planted families -- the LRM and the
MMM -- plant the half-swap ``sigma(i) = i + n/2 (mod n)``, verified here as
``S'(sigma) = 0`` at ``rew0`` / ``pert0``.

Nothing is recomputed on the graphs: every restart's permutation is already in
``solutions_v2/{method}/{type}/Permutations/*.csv``, and S' is recovered from the
stored raw S and fixed-point count. So this is post-hoc scoring, no compute.

The rung matters. ``sigma`` is an exact automorphism only at the zero rung.
Past it the perturbation makes it approximate, so the accuracy columns
(``exact``, ``frac_correct``) are interpretable as a ground truth *only* where
``planted_is_exact`` is true; everywhere else the honest quantity is the distance
to ``sigma``, reported against a random-derangement null of the same n.
"""

import argparse
import os
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PLANTED_TYPES = {"LRM_ER_rewired": "rew", "MMM_swapped": "pert"}

NAME_RE = re.compile(
    r"^(?P<alg>.+)_permutations_(?P<fam>LRM_ER|MMM)"
    r"_nNodes(?P<n>\d+)_density(?P<density>\d+)"
    r"_(?P<axis>rew|pert)(?P<level>\d+)_sim(?P<index>\d+)\.csv$"
)

NULL_SAMPLES = 2000


def half_swap(n):
    """The planted map: node i and node i + n/2 exchange."""
    return np.concatenate([np.arange(n // 2, n), np.arange(n // 2)])


def cayley_distance(perm, target):
    """n minus the number of cycles of ``perm o target^-1`` -- the minimum
    number of transpositions taking one permutation to the other."""
    n = len(perm)
    inv = np.empty(n, dtype=int)
    inv[target] = np.arange(n)
    comp = inv[perm]
    seen = np.zeros(n, dtype=bool)
    cycles = 0
    for start in range(n):
        if seen[start]:
            continue
        cycles += 1
        j = start
        while not seen[j]:
            seen[j] = True
            j = comp[j]
    return n - cycles


def derangement_null(n, rng, samples=NULL_SAMPLES):
    """Where a random derangement lands, for the same n. Rejection sampling is
    fine here: the probability a random permutation is a derangement is ~1/e."""
    target = half_swap(n)
    fracs = np.empty(samples)
    cayleys = np.empty(samples)
    exact = 0
    for k in range(samples):
        while True:
            p = rng.permutation(n)
            if not np.any(p == np.arange(n)):
                break
        fracs[k] = float(np.mean(p == target))
        cayleys[k] = cayley_distance(p, target)
        exact += int(np.array_equal(p, target))
    return {
        "null_frac_correct": float(np.mean(fracs)),
        "null_cayley": float(np.mean(cayleys)),
        "null_cayley_norm": float(np.mean(cayleys)) / (n - 1),
        "null_exact_rate": exact / samples,
    }


def scan(solutions_dir):
    rows = []
    nulls = {}
    rng = np.random.default_rng(20260827)
    for method in sorted(os.listdir(solutions_dir)):
        for gtype, axis_name in PLANTED_TYPES.items():
            pdir = os.path.join(solutions_dir, method, gtype, "Permutations")
            if not os.path.isdir(pdir):
                continue
            for fname in sorted(os.listdir(pdir)):
                m = NAME_RE.match(fname)
                if not m:
                    continue
                n = int(m.group("n"))
                if n % 2:
                    raise ValueError(f"odd n has no half-swap: {fname}")
                if n not in nulls:
                    nulls[n] = derangement_null(n, rng)
                target = half_swap(n)
                df = pd.read_csv(os.path.join(pdir, fname))
                node_cols = [f"Node_{i}" for i in range(n)]
                missing = [c for c in node_cols if c not in df.columns]
                if missing:
                    raise ValueError(f"{fname}: missing {missing[:3]}")
                denom_s = n * (n - 1)
                for _, r in df.iterrows():
                    perm = r[node_cols].to_numpy(dtype=int)
                    if np.sort(perm).tolist() != list(range(n)):
                        raise ValueError(f"{fname} run {r['Run']}: not a permutation")
                    fp = int(r["Fixed_Points"])
                    denom_sp = denom_s - fp * (fp - 1)
                    rows.append(
                        {
                            "method": method,
                            "graph_type": gtype,
                            "family": m.group("fam"),
                            "n": n,
                            "density": int(m.group("density")),
                            "axis": axis_name,
                            "level": int(m.group("level")),
                            "planted_is_exact": int(m.group("level")) == 0,
                            "graph_index": int(m.group("index")),
                            "run": int(r["Run"]),
                            "S": float(r["Value"]),
                            "S_prime": float(r["Value"]) * denom_s / denom_sp
                            if denom_sp > 0
                            else np.nan,
                            "fixed_points": fp,
                            "exact": bool(np.array_equal(perm, target)),
                            "frac_correct": float(np.mean(perm == target)),
                            "cayley": cayley_distance(perm, target),
                            "cayley_norm": cayley_distance(perm, target) / (n - 1),
                            **nulls[n],
                        }
                    )
    return pd.DataFrame(rows)


def summarise(runs):
    """One row per (method, cell). ``exact_rate`` is over restarts; ``graph_hit_rate``
    is the share of graphs with at least one exact restart -- the two answer
    different questions and neither substitutes for the other."""
    keys = ["method", "graph_type", "family", "n", "density", "axis", "level",
            "planted_is_exact"]
    best = runs.loc[runs.groupby(keys + ["graph_index"])["S_prime"].idxmin()]
    g = runs.groupby(keys, dropna=False)
    out = g.agg(
        graphs=("graph_index", "nunique"),
        restarts=("run", "size"),
        exact_rate=("exact", "mean"),
        median_frac_correct=("frac_correct", "median"),
        median_cayley_norm=("cayley_norm", "median"),
        median_sprime=("S_prime", "median"),
        null_frac_correct=("null_frac_correct", "first"),
        null_cayley_norm=("null_cayley_norm", "first"),
    ).reset_index()
    b = best.groupby(keys, dropna=False).agg(
        graph_hit_rate=("exact", "mean"),
        best_median_frac_correct=("frac_correct", "median"),
        best_median_cayley_norm=("cayley_norm", "median"),
    ).reset_index()
    return out.merge(b, on=keys, how="left")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--solutions-dir", default="solutions_v2")
    ap.add_argument("--prefix", default="planted_recovery")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()

    runs = scan(args.solutions_dir)
    if runs.empty:
        raise SystemExit(f"no planted-family permutations under {args.solutions_dir}")
    os.makedirs(args.results_dir, exist_ok=True)
    runs_path = os.path.join(args.results_dir, f"{args.prefix}_runs.csv")
    summ = summarise(runs)
    summ_path = os.path.join(args.results_dir, f"{args.prefix}_summary.csv")
    runs.to_csv(runs_path, index=False)
    summ.to_csv(summ_path, index=False)

    # Coverage is printed rather than asserted: a method whose test-set run is
    # incomplete must be visible as a short cell, not averaged over silently.
    short = summ[summ["graphs"] != 100]
    print(f"{len(runs)} restarts, {summ['method'].nunique()} methods, {len(summ)} cells")
    print(f"wrote {runs_path} and {summ_path}")
    if len(short):
        print(f"WARNING: {len(short)} cells do not have 100 graphs:")
        print(short[["method", "graph_type", "n", "density", "level", "graphs"]]
              .to_string(index=False))
    zero = summ[summ["planted_is_exact"]]
    print("\nexact recovery at the zero rung (planted map is an automorphism there):")
    print(zero.groupby("method")["exact_rate"].mean().sort_values(ascending=False)
          .to_string())


if __name__ == "__main__":
    main()
