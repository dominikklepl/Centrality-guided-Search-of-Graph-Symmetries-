#!/usr/bin/env python3
"""Does guidance get TS to the same solution in fewer iterations?

The alignment probe (`scripts/move_centrality_alignment.py`) answered where the
guidance signal lives: on BA the unguided search already picks centrality-similar
swaps, and on ER/LRM it is at chance. What it cannot answer is the question that
matters for the method -- guidance is measurably *slower per iteration*, but is it
*faster per unit of progress*? A prior that reorders moves the objective already
evaluates exactly cannot improve the final answer of an exhaustive scan, but it
can change the **path**: which basin the search walks into and how many iterations
it spends getting there. That is a claim about the trajectory, not the optimum,
and it is measurable at equal iteration count.

So: run the same graph from the same initial permutation under each arm and
reconstruct the whole best-so-far curve, then read three things off it.

* `iters_to_final` -- the iteration at which the arm last improved. `robust_tabu`
  tracks this internally as `last_improved` but does not return it, so the curve
  is built here as the search runs, one score per visited state.
* `iters_to_target` -- iterations to first reach the **common target**, the worst
  of the arms' final scores on that graph. This is the anytime comparison and the
  primary number: it asks how long each arm needed to reach a bar all of them
  cleared, which is the only comparison that is not decided by the final score.
* `auc` -- mean best-so-far S' over the run, normalised by the common target, so
  an arm that spends the whole budget near its answer scores below one.

**Tenure is crossed with guidance, not held fixed.** The adopted TS and SGTS
configurations disagree on tenure (`tenure_lo` 1.247 against 0.428), and that
disagreement is not a nuisance to be controlled away: the tabu tenure exists to
stop the search cycling, and if guidance already breaks cycles then a guided arm
*should* tune to a shorter one. Under that reading the short tenure is an effect
of guidance and holding it fixed would measure a configuration nobody adopted.
So every guidance arm is run at **both** tenures. The diagonal
(plain @ TS tenure, guided @ SGTS tenure) is the deployed comparison; the
off-diagonal is what tests the mechanism -- if the short tenure is guidance-
enabled, plain should lose more by moving to it than the guided arms do, and the
interaction is the evidence. `--tenures` selects a subset.

The states are recorded through the `guidance` hook, which `_one_run` intersects
with the feasible set: returning an all-True mask records the trajectory while
leaving the search bit-identical to an unhooked run. The mask arm returns its
real mask from the same hook, so recording and masking are one callable and
cannot drift apart.

    uv run python scripts/guidance_convergence.py --graphs-per-cell 3 --seeds 3

Writes `results/guidance_convergence.csv`, one row per (graph, seed, arm,
centrality).
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import pickle
import sys
import time

# One BLAS thread per worker. The search is O(n^2) numpy on n=100, i.e. memory
# bound, so threaded BLAS buys nothing and oversubscribes the pool. Set before
# numpy is imported or it is ignored.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.tabu.delta import cost  # noqa: E402
from src.tabu.tabu import robust_tabu  # noqa: E402
from src.tabu.tabu_centrality import centrality_values, make_gain  # noqa: E402
from src.utils.cluster import available_cores  # noqa: E402
from src.utils.objective import max_fixed_points  # noqa: E402

# The adopted SGTS guidance, read off hyperparameters/tabu_centrality_hyperopt.
BIAS_STRENGTH = 0.0722684182740041
BETA = 0.0013501437261933295
CANDIDATE_FRACTION = 0.9967203619858049
SGTS_TENURE = (0.428106262032396, 0.2684128951040999)
TS_TENURE = (1.2473343487098438, 0.0001928474722456765)
TENURES = {"ts": TS_TENURE, "sgts": SGTS_TENURE}
PATH_STRIDE = 20
REFERENCE = ("plain", "-", "ts")

DEFAULT_GRAPHS = (
    "data/test/BA/BA_nNodes100_density15.p",
    "data/test/BA/BA_nNodes100_density40.p",
    "data/test/ER/ER_nNodes100_density15.p",
    "data/test/ER/ER_nNodes100_density40.p",
    "data/test/LRM_ER_rewired/LRM_ER_nNodes100_density15_rew10.p",
    "data/test/LRM_ER_rewired/LRM_ER_nNodes100_density40_rew10.p",
    "data/test/MMM_swapped/MMM_nNodes100_density15_pert4.p",
    "data/test/MMM_swapped/MMM_nNodes100_density40_pert4.p",
)


def family_of(path: str) -> str:
    base = os.path.basename(path)
    for fam in ("MMM", "LRM", "BA", "ER"):
        if base.startswith(fam):
            return fam
    return "?"


def sprime_of(A: np.ndarray, sigma: np.ndarray, n: int) -> float:
    """S' from scratch, the same quantity `_one_run` tracks incrementally."""
    D = cost(A, sigma)
    F = int((sigma == np.arange(n)).sum())
    return float(D / (n * (n - 1) - F * (F - 1)))


class Recorder:
    """Scores each visited state as it is visited, keeping no state history.

    Retaining the full walk and scoring it afterwards is the same arithmetic but
    holds 12 x `iterations` x n permutations per graph, which is what killed the
    first run of this probe. Only the running best and one subsampled state in
    PATH_STRIDE survive here.
    """

    def __init__(self, A: np.ndarray):
        self.A = A
        self.n = A.shape[0]
        self.curve: list[float] = []
        self.path: list[np.ndarray] = []
        self.run = np.inf
        self.i = 0

    def see(self, sigma) -> None:
        s = np.asarray(sigma)
        self.run = min(self.run, sprime_of(self.A, s, self.n))
        self.curve.append(self.run)
        if self.i % PATH_STRIDE == 0:
            self.path.append(s.astype(np.int16))
        self.i += 1


def run_arm(A, arm, centrality, iterations, seed, tenure, mfp):
    """One search, returning its best-so-far curve and the score it reports.

    `guidance` is the recorder in every arm; in the mask arm it is *also* the
    mask, so the hook the search sees is the same object either way.
    """
    n = A.shape[0]
    rec = Recorder(A)
    M = None
    if arm != "plain":
        M = 1.0 / (BETA + np.abs(centrality_values(A, centrality)[:, None]
                                 - centrality_values(A, centrality)[None, :]))
        np.fill_diagonal(M, 0.0)

    if arm == "mask":
        keep = max(1, int(round(CANDIDATE_FRACTION * n * (n - 1) / 2)))

        def hook(sigma):
            rec.see(sigma)
            g = make_gain(M)(sigma)
            upper = np.triu(np.ones((n, n), dtype=bool), k=1)
            vals = g[upper]
            if vals.size <= keep:
                return np.ones((n, n), dtype=bool)
            cut = np.partition(vals, vals.size - keep)[vals.size - keep]
            return g >= cut
    else:
        allow = np.ones((n, n), dtype=bool)

        def hook(sigma):
            rec.see(sigma)
            return allow

    bias = make_gain(M) if arm == "bias" else None
    strength = BIAS_STRENGTH if arm == "bias" else 0.0
    best_state, best = robust_tabu(
        A, iterations=iterations, runs=1, fp=mfp, seed=seed,
        tenure_lo=tenure[0], tenure_hi=tenure[0] + tenure[1],
        guidance=hook, bias=bias, bias_strength=strength,
    )
    # The path is kept subsampled: the divergence questions are about where the
    # trajectories separate and how far apart they stay, neither of which needs
    # every state, and 12 configurations x 30000 x n would dominate memory.
    path = np.asarray(rec.path, dtype=np.int16)
    return np.asarray(rec.curve), float(best), np.asarray(best_state), path


def cache_key(path, gi, seed, arm, centrality, tname, iterations) -> str:
    stem = os.path.basename(path)[:-2]
    return f"{stem}_g{gi}_s{seed}_{arm}_{centrality}_{tname}_i{iterations}.npz"


def config_task(job):
    """One configuration of one (graph, seed) -- the parallel unit, and the cache
    entry.

    The 2x2 was originally one task because the common target is defined across a
    graph's configurations, but a whole 2x2 at the deployed 30000 iterations runs
    for ~25 minutes, which no single foreground call can hold. So each search is
    its own task, its result is cached to disk, and the target and the divergence
    columns are computed in the assemble pass over the cache. That also makes the
    run resumable: an interrupted pass loses at most one search per worker.
    """
    path, gi, seed, arm, centrality, tname, iterations, cache_dir = job
    out = os.path.join(cache_dir, cache_key(path, gi, seed, arm, centrality,
                                            tname, iterations))
    if os.path.exists(out):
        return out, True
    graphs = pickle.load(open(os.path.join(PROJECT_ROOT, path), "rb"))
    A = np.asarray(graphs[gi], dtype=float)
    curve, best, best_state, walk = run_arm(
        A, arm, centrality, iterations, seed, TENURES[tname],
        max_fixed_points(A.shape[0]))
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, curve=curve.astype(np.float32), best=best,
                        best_state=best_state.astype(np.int16), walk=walk)
    os.replace(tmp, out)          # so an interrupted write is never read back
    return out, False


def assemble_unit(path, gi, seed, arms, centralities, tenures, iterations,
                  cache_dir):
    """Rows for one (graph, seed), read back from the cache. Missing configs are
    skipped, so a partial pass assembles what exists rather than failing."""
    n = None
    family = family_of(path)
    runs = {}
    for arm in arms:
        for centrality in (["-"] if arm == "plain" else centralities):
            for tname in tenures:
                f = os.path.join(cache_dir, cache_key(
                    path, gi, seed, arm, centrality, tname, iterations))
                if not os.path.exists(f):
                    continue
                d = np.load(f)
                runs[(arm, centrality, tname)] = (
                    d["curve"], float(d["best"]), d["best_state"], d["walk"])
                n = len(d["best_state"])
    if not runs:
        return []
    target = max(r[1] for r in runs.values())
    # Every configuration starts from the same permutation, so the trajectories
    # are directly comparable and any separation is caused by the guidance or the
    # tenure. The reference is the plain arm at TS's own tenure -- the deployed
    # unguided search -- and the divergence columns are all against it.
    ref = runs.get(REFERENCE)
    rows = []
    for (arm, centrality, tname), (curve, best, best_state, walk) in runs.items():
        hit = np.argmax(curve <= target + 1e-15)
        improved = np.nonzero(np.diff(curve) < 0)[0]
        div_first, div_mean, div_best = float("nan"), float("nan"), float("nan")
        if ref is not None:
            rp = ref[3]
            k = min(len(rp), len(walk))
            differs = (walk[:k] != rp[:k]).any(axis=1)
            # In stride units, so it reads in iterations without pretending to a
            # resolution the subsampling does not have.
            div_first = (float(np.argmax(differs)) * PATH_STRIDE
                         if differs.any() else float("nan"))
            div_mean = float((walk[:k] != rp[:k]).mean())
            div_best = float((best_state != ref[2]).mean())
        rows.append({
            "family": family, "graph": os.path.basename(path),
            "graph_index": gi, "n": n, "seed": seed,
            "arm": arm, "centrality": centrality,
            "tenure": tname, "tenure_lo": TENURES[tname][0],
            "deployed": int((arm == "plain") == (tname == "ts")),
            "iterations": iterations,
            "final_sprime": best,
            "target_sprime": target,
            "iters_to_target": int(hit),
            "iters_to_final": int(improved[-1] + 1) if improved.size else 0,
            "n_improvements": int(improved.size),
            "auc": float(curve.mean() / target) if target > 0 else float("nan"),
            "diverge_iter": div_first,
            "path_dist_mean": div_mean,
            "best_dist_to_ref": div_best,
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", nargs="*", default=list(DEFAULT_GRAPHS))
    ap.add_argument("--graphs-per-cell", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--iterations", type=int, default=30000)
    ap.add_argument("--centralities", default="eigenvector,degree")
    ap.add_argument("--arms", default="plain,bias,mask")
    ap.add_argument("--tenures", default="ts,sgts",
                    help="tenure settings to cross with the guidance arms")
    ap.add_argument("--workers", type=int, default=available_cores())
    ap.add_argument("--csv", default="results/guidance_convergence.csv")
    ap.add_argument("--cache-dir", default="runs/guidance_convergence",
                    help="per-search cache; the run resumes from whatever is here")
    ap.add_argument("--max-seconds", type=float, default=8 * 60,
                    help="stop launching after this long and assemble what exists")
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()

    centralities = [c for c in args.centralities.split(",") if c]
    arms = [a for a in args.arms.split(",") if a]
    tenures = [t for t in args.tenures.split(",") if t]

    cache_dir = os.path.join(PROJECT_ROOT, args.cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    # Same seed across every configuration means the same initial permutation, so
    # a difference in the curve is the guidance or the tenure and not the start.
    units, jobs = [], []
    for path in args.graphs:
        ngraphs = len(pickle.load(open(os.path.join(PROJECT_ROOT, path), "rb")))
        for gi in range(min(args.graphs_per_cell, ngraphs)):
            for seed in range(args.seeds):
                units.append((path, gi, seed))
                for arm in arms:
                    for c in (["-"] if arm == "plain" else centralities):
                        for tname in tenures:
                            jobs.append((path, gi, seed, arm, c, tname,
                                         args.iterations, cache_dir))

    todo = [j for j in jobs
            if not os.path.exists(os.path.join(cache_dir, cache_key(*j[:7])))]
    print(f"{len(units)} units, {len(jobs)} configs, {len(todo)} to run, "
          f"{args.workers} workers, budget {args.max_seconds}s", flush=True)

    if todo and not args.assemble_only:
        start = time.monotonic()
        done = 0
        with mp.Pool(min(args.workers, len(todo))) as pool:
            it = pool.imap_unordered(config_task, todo)
            bar = tqdm(it, total=len(todo), unit="search", smoothing=0.05)
            for out, cached in bar:
                done += 1
                bar.set_postfix_str(os.path.basename(out)[:44])
                # Stop cleanly inside the caller's time budget rather than being
                # killed mid-write; the cache makes the next pass pick up here.
                if time.monotonic() - start > args.max_seconds:
                    bar.close()
                    print("time budget reached, stopping", flush=True)
                    pool.terminate()
                    break

    rows = []
    for path, gi, seed in units:
        rows.extend(assemble_unit(path, gi, seed, arms, centralities, tenures,
                                  args.iterations, cache_dir))
    if not rows:
        print("no cached configs yet, nothing to write")
        return 0

    out = os.path.join(PROJECT_ROOT, args.csv)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    remaining = sum(
        1 for j in jobs
        if not os.path.exists(os.path.join(cache_dir, cache_key(*j[:7]))))
    print(f"wrote {len(rows)} rows -> {args.csv} ({remaining} configs remaining)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
