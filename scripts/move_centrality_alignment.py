#!/usr/bin/env python3
"""Does the move that lowers S' most also swap centrality-similar nodes?

Plain TS is the strongest method in V2 and it is told nothing about centrality:
every iteration it scans the whole swap neighbourhood and takes the best move on
S' alone. If the paper's premise is right -- that centrality similarity is what
makes two nodes interchangeable in an approximate automorphism -- then the moves
the unguided search picks on S' should *already* be centrality-guided moves. The
guidance would then not be new information but a cheaper route to the same
ranking, which is a claim about the objective rather than about the method, and
is testable without running a guided arm at all.

So: drive a real search, sample the states it visits, and at each state
recompute the candidate S' of every feasible swap exactly as `tabu._one_run`
does, beside the two centrality quantities:

* `gain(u,v) = M[u,s(v)] + M[v,s(u)] - M[u,s(u)] - M[v,s(v)]` -- the guidance's
  own score, i.e. how much the swap improves the agreement between each position
  and its image. This is what SGTS thresholds and biases with.
* `pair_sim = M[u,v]` -- the literal reading, how centrality-similar the two
  swapped nodes are to each other.

Reported per (graph, state, centrality):

* `rho_gain`, `rho_pairsim` -- Spearman correlation with the *improvement*
  (`-cand`), so **positive means the theory holds**: the moves that lower S'
  most are the centrality-favoured ones.
* `rho_gain_partial_degree` -- the same, with degree gain partialled out of both
  sides on ranks. Degree is the near-tautological channel (swapping two nodes of
  very different degree moves many edges and so costs D directly), and the
  question worth answering is whether eigenvector, betweenness and clustering
  say anything past it.
* `chosen_gain_pct` -- where the move the search actually took sits in the gain
  ranking of the feasible moves, as a fraction. 0.5 is no alignment, 1.0 is the
  highest-gain move in the neighbourhood.
* `best10_gain_pct` -- the same averaged over the ten best moves on S', which
  separates "the single best move happens to be centrality-similar" from "the
  good end of the neighbourhood is".

Each row is also computed against **shuffled centralities** (the same values on
the wrong nodes, one permutation per graph and measure), which is the null: it
holds the marginal distribution of M fixed and destroys only the association
with structure. A `rho` that survives shuffling is an artifact of the matrix's
shape, not of centrality.

    uv run python scripts/move_centrality_alignment.py --arm plain \\
        --graphs-per-cell 3 --iterations 1500 --every 100

Writes `results/move_centrality_alignment.csv` (one row per graph x state x
centrality x arm x centrality-source). The guided arm (`--arm guided`) runs the
same probe with the adopted SGTS bias switched on, so the two can be compared on
whether guidance changes which moves are available or only which are picked.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import pickle
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.tabu.delta import build_delta, cost  # noqa: E402
from src.tabu.tabu import robust_tabu  # noqa: E402
from src.tabu.tabu_centrality import centrality_values, make_gain  # noqa: E402
from src.utils.objective import max_fixed_points  # noqa: E402

CENTRALITIES = ("eigenvector", "betweenness", "degree", "clustering")
INF = np.inf


def similarity(values: np.ndarray, beta: float) -> np.ndarray:
    """M[i,j] = 1/(beta + |c_i - c_j|), diagonal zeroed.

    Rebuilt here from the values rather than taken from
    `tabu_centrality.similarity_matrix` so the shuffled null can reuse the same
    expression on permuted values without going through the environment variable
    that arm reads.
    """
    M = 1.0 / (beta + np.abs(values[:, None] - values[None, :]))
    np.fill_diagonal(M, 0.0)
    return M


def rank(x: np.ndarray) -> np.ndarray:
    """Average-tie ranks, so Spearman is Pearson on these."""
    order = np.argsort(x, kind="stable")
    r = np.empty(x.size, dtype=float)
    r[order] = np.arange(x.size, dtype=float)
    # Average over tied runs.
    xs = x[order]
    start = 0
    for i in range(1, xs.size + 1):
        if i == xs.size or xs[i] != xs[start]:
            if i - start > 1:
                r[order[start:i]] = r[order[start:i]].mean()
            start = i
    return r


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rank(x), rank(y))


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Spearman of x and y with z removed, i.e. Pearson of the rank residuals."""
    rx, ry, rz = rank(x), rank(y), rank(z)
    zc = rz - rz.mean()
    denom = float((zc * zc).sum())
    if denom == 0:
        return float("nan")
    rx = rx - zc * float((rx * zc).sum()) / denom
    ry = ry - zc * float((ry * zc).sum()) / denom
    return pearson(rx, ry)


def candidate_sprime(A: np.ndarray, sigma: np.ndarray, mfp: int):
    """Every feasible swap's S', exactly as `tabu._one_run` computes it.

    Returns `(cand, feasible)` with `cand = INF` off the feasible upper triangle.
    The tabu list is deliberately not applied: this asks what the *objective*
    ranks best, not what the search was allowed to take that iteration.
    """
    n = A.shape[0]
    idx = np.arange(n)
    delta = build_delta(A, sigma)
    D = cost(A, sigma)
    fix = (sigma == idx).astype(np.int64)
    P = (sigma[:, None] == idx[None, :]).astype(np.int64)
    F = int(fix.sum())
    F_new = F - fix[:, None] - fix[None, :] + P + P.T
    feasible = np.triu(np.ones((n, n), dtype=bool), k=1) & (F_new <= mfp)
    denom = np.where(feasible, n * (n - 1) - F_new * (F_new - 1), 1)
    cand = np.where(feasible, (D + delta) / denom, INF)
    return cand, feasible


def truth_pairs(sigma, target):
    """Swaps that put at least one position on its planted image.

    Swapping positions u and v sends u to sigma(v) and v to sigma(u), so the
    move is a step towards the planted permutation when either lands correctly.
    Needed because the state-wide Spearman averages over ~4950 candidate swaps
    of which a handful are the ones that actually build the symmetry: guidance
    could rank those correctly and still show a flat correlation.
    """
    s = np.asarray(sigma)
    return (s[None, :] == target[:, None]) | (s[:, None] == target[None, :])


def probe_state(A, sigma, mfp, mats, beta, target=None):
    """One visited state: the alignment statistics for every centrality.

    `mats` maps (source, centrality) -> M, so the real and shuffled arms are
    scored on the same state and the same candidate ranking.
    """
    cand, feasible = candidate_sprime(A, np.asarray(sigma), mfp)
    if not feasible.any():
        return []
    sel = feasible
    c = cand[sel]
    improvement = -c
    chosen = np.unravel_index(np.argmin(np.where(feasible, cand, INF)), cand.shape)
    order = np.argsort(c)
    best10 = order[: min(10, c.size)]

    # Degree gain is the control, and it must come from the *real* values --
    # partialling a shuffled degree out would remove nothing.
    deg_gain = None
    rows = []
    for (source, ctype), M in mats.items():
        g = make_gain(M)(np.asarray(sigma))[sel]
        if source == "real" and ctype == "degree":
            deg_gain = g
    truth = None
    if target is not None:
        tp = truth_pairs(sigma, target)[sel]
        truth = tp if tp.any() else None
    imp_rank = rank(improvement)

    for (source, ctype), M in mats.items():
        gain_full = make_gain(M)(np.asarray(sigma))
        g = gain_full[sel]
        sim = M[sel]
        gr = rank(g)
        scale = max(1, c.size - 1)
        rows.append({
            # Where the moves towards the planted permutation sit in the gain
            # ranking, against where they sit in the objective's own ranking.
            # Both are percentiles of the same feasible set, so gain > sprime
            # means centrality points at the answer better than S' does.
            "truth_gain_pct": (float("nan") if truth is None
                               else float(gr[truth].mean() / scale)),
            "truth_sprime_pct": (float("nan") if truth is None
                                 else float(imp_rank[truth].mean() / scale)),
            "n_truth": 0 if truth is None else int(truth.sum()),
            "source": source,
            "centrality": ctype,
            "n_feasible": int(c.size),
            "rho_gain": spearman(g, improvement),
            "rho_pairsim": spearman(sim, improvement),
            "rho_gain_partial_degree": (
                float("nan") if ctype == "degree" or deg_gain is None
                else partial_spearman(g, improvement, deg_gain)),
            # Fraction of feasible moves whose gain is below the chosen move's.
            "chosen_gain_pct": float((g < gain_full[chosen]).mean()),
            "chosen_sim_pct": float((sim < M[chosen]).mean()),
            "best10_gain_pct": float(np.mean(gr[best10]) / max(1, c.size - 1)),
            "best_sprime": float(c.min()),
        })
    return rows


def visited_states(A, iterations, every, seed, bias_strength, beta, ctype):
    """States a real TS run passes through, sampled every `every` iterations.

    Recorded through the `guidance` hook, which `robust_tabu` calls once per
    iteration and intersects with the feasible set -- returning an all-true mask
    leaves the search bit-identical to one run without it, so the probe observes
    the plain arm rather than a perturbed one.
    """
    n = A.shape[0]
    mfp = max_fixed_points(n)
    seen: list[np.ndarray] = []
    allow = np.ones((n, n), dtype=bool)

    def recorder(sigma):
        seen.append(np.asarray(sigma).copy())
        return allow

    bias = None
    if bias_strength:
        bias = make_gain(similarity(centrality_values(A, ctype), beta))
    robust_tabu(A, iterations=iterations, runs=1, fp=mfp, seed=seed,
                guidance=recorder, bias=bias, bias_strength=bias_strength)
    assert seen, "the search recorded no state"
    return [(i, seen[i]) for i in range(0, len(seen), every)]


def load_graphs(path, limit):
    with open(path, "rb") as fh:
        store = pickle.load(fh)
    keys = sorted(store)[:limit]
    return [(k, np.asarray(store[k], dtype=float)) for k in keys]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", nargs="*", default=[
        "data/test/ER/ER_nNodes100_density15.p",
        "data/test/BA/BA_nNodes100_density15.p",
        "data/test/LRM_ER_rewired/LRM_ER_nNodes100_density15_rew10.p",
        "data/test/MMM_swapped/MMM_nNodes100_density40_pert4.p",
    ], help="graph pickles to probe; one cell each")
    ap.add_argument("--graphs-per-cell", type=int, default=3)
    ap.add_argument("--iterations", type=int, default=1500)
    ap.add_argument("--every", type=int, default=100,
                    help="sample one visited state per this many iterations")
    ap.add_argument("--beta", type=float, default=0.0013501437261933295,
                    help="the adopted SGTS beta")
    ap.add_argument("--arm", choices=("plain", "guided"), default="plain")
    ap.add_argument("--bias-strength", type=float, default=0.0722684182740041,
                    help="adopted SGTS bias_strength; used only by --arm guided")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", default="results/move_centrality_alignment.csv")
    args = ap.parse_args()

    bias_strength = args.bias_strength if args.arm == "guided" else 0.0
    rows = []
    for path in args.graphs:
        full = os.path.join(PROJECT_ROOT, path)
        if not os.path.exists(full):
            print(f"missing, skipped: {path}", file=sys.stderr)
            continue
        family = os.path.basename(path).split("_")[0]
        for gi, (key, A) in enumerate(load_graphs(full, args.graphs_per_cell)):
            n = A.shape[0]
            mfp = max_fixed_points(n)
            mats = {}
            for ctype in CENTRALITIES:
                vals = centrality_values(A, ctype)
                mats[("real", ctype)] = similarity(vals, args.beta)
                rng = np.random.default_rng(abs(hash((path, gi, ctype))) % 2**32)
                mats[("shuffled", ctype)] = similarity(
                    vals[rng.permutation(vals.size)], args.beta)
            # The planted permutation, where there is one. Both LRM and MMM are
            # built by mirroring a base on n/2 nodes, so sigma*(i) = i + n/2.
            target = (np.arange(n) + n // 2) % n if family in ("LRM", "MMM") else None
            states = visited_states(A, args.iterations, args.every,
                                    args.seed + gi, bias_strength, args.beta,
                                    "eigenvector")
            for it, sigma in states:
                for row in probe_state(A, sigma, mfp, mats, args.beta, target):
                    row.update(arm=args.arm, family=family, graph=os.path.basename(path),
                               graph_index=key, n=n, iteration=it)
                    rows.append(row)
            print(f"{os.path.basename(path)}[{key}]: {len(states)} states",
                  file=sys.stderr)

    if not rows:
        print("no rows produced", file=sys.stderr)
        return 1
    fields = ["arm", "family", "graph", "graph_index", "n", "iteration", "source",
              "centrality", "n_feasible", "rho_gain", "rho_pairsim",
              "rho_gain_partial_degree", "chosen_gain_pct", "chosen_sim_pct",
              "best10_gain_pct", "truth_gain_pct", "truth_sprime_pct", "n_truth",
              "best_sprime"]
    out = os.path.join(PROJECT_ROOT, args.csv)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    # A whole-path run at --every 1 is ~12k rows per graph, so the full-path
    # artifacts are written gzipped; the sampled ones stay plain text.
    opener = (lambda p, m: gzip.open(p, m + "t", newline="")) if out.endswith(".gz") \
        else (lambda p, m: open(p, m, newline=""))
    if os.path.exists(out):
        # Arms accumulate: a second invocation with --arm guided replaces only
        # its own rows, so one file holds both.
        with opener(out, "r") as fh:
            existing = [r for r in csv.DictReader(fh) if r.get("arm") != args.arm]
        if existing:
            rows = [{k: r.get(k, "") for k in fields} for r in existing] + rows
    with opener(out, "w") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.csv} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
