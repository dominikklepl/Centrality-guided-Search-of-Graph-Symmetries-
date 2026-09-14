#!/usr/bin/env python3
"""Does the centrality *information* do the work, or just the guided code path?

Reading a tuned guidance strength off its search range does not answer this. A
strength can sit near its floor and still decide the outcome -- SGQSA's does,
because both its arms initialise at the barycenter, where the Frank-Wolfe
gradient is near-symmetric and an arbitrarily small linear term picks the first
vertex. Direction decides, magnitude does not. So the question has to be asked of
the information, not of the parameter:

    real      the four centralities as published
    shuffled  the same values on the wrong nodes -- identical marginals,
              identical similarity matrix, only the node-structure association
              destroyed
    uniform_fp  every node equally central, but the matrix keeps its zeroed
              diagonal -- no centrality information, yet still a fixed-point
              repellent, which is guidance of a kind
    uniform   the same with the diagonal left flat too, so nothing is left

All four run the *guided* arm: same parameters, same restart count, same
budget, same seeds. That is what makes `uniform` a better off arm than the plain
method -- comparing SGTS against TS also compares two code paths, and for SGQSA
it silently compares four effective restarts against one
(`scripts/hyperopt_qsa.py:105`).

Read it as:

    real ~ shuffled          the guidance is a perturbation; any structured
                             nudge does as well and the centrality claim is not
                             supported
    real < shuffled          the centrality information is doing the work
    shuffled ~ uniform_fp    the node values contribute nothing beyond the
                             fixed-point repulsion the zero diagonal supplies
    uniform_fp < uniform     part of the guided arm's advantage was never
                             centrality: it was that repulsion

Training graphs, deliberately: the parameters were tuned on them under `real`,
so the real arm runs with home advantage. A real arm that fails to win here
cannot win on the test set.

The four arms run concurrently and each graph is appended to
`<out>.<arm>.partial.csv` the moment it is solved, so a run that dies keeps what
it had -- rerun the same command and it picks up where it stopped -- and

    python scripts/guidance_control_ab.py --out <same out> --report

prints the paired comparison over the graphs finished in all four arms so far,
without running anything. Safe to call mid-run.

    python scripts/guidance_control_ab.py --method tabu_centrality --workers 32
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))

CONTROLS = ("real", "shuffled", "uniform_fp", "uniform", "knobs_off")

# `uniform` degrades the guidance until it carries nothing but still spends the
# guided arm's restarts and random draws; `knobs_off` instead builds the real
# matrices and then switches the two channels off by parameter -- the candidate
# list keeps the whole neighbourhood and the bias has zero strength. The two
# should agree graph for graph if the inertness argument for `uniform` is right
# (a constant gain passes every pair through `make_guidance`, and `robust_tabu`
# skips the bias when its standard deviation is zero). Running both turns that
# argument into a measurement. Where they disagree, the difference is the RNG
# consumption of the guided path, not guidance.
KNOBS_OFF = dict(candidate_fraction=1.0, bias_strength=0.0, guidance_mode="mask")

# The SGTS incumbent, read off the live journal: the search has not finished, so
# hyperparameters/tabu_centrality_hyperopt/best_params.pkl does not exist yet.
# Overridden by the pickle as soon as there is one -- see `load_params`.
SGTS_INCUMBENT = dict(
    iterations=30000, tenure_lo_ratio=0.88123, tenure_span=0.14445,
    beta=0.00338, centrality_type="all", guidance_mode="both",
    candidate_fraction=0.97728, bias_strength=0.01281, weights=None,
)


def load_params(method):
    """The adopted parameters if the search has finished, the incumbent if not."""
    import pickle
    path = os.path.join(PROJECT_ROOT, "hyperparameters",
                        f"{method}_hyperopt", "best_params.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            params = dict(pickle.load(fh))
        params.setdefault("guidance_mode", "both")
        return params, "best_params.pkl"
    if method != "tabu_centrality":
        raise SystemExit(
            f"{path} does not exist and no incumbent is hard-coded for {method}")
    return dict(SGTS_INCUMBENT), "journal incumbent"


# Runs in a child process, one per control: SYM_GUIDANCE_CONTROL is read at
# import time, so a single process cannot hold two arms at once.
#
# It emits one ROW line per graph as that graph lands, rather than returning the
# arm in one block. Two reasons: an arm over the test set is tens of minutes, so
# a run that dies at 90% should not lose 90%; and `--report` can read the partial
# files mid-run and print the paired comparison over whatever prefix of graphs
# every arm has finished.
WORKER = r'''
import json, os, pickle, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.environ["SYM_ROOT"])
sys.path.insert(0, os.path.join(os.environ["SYM_ROOT"], "scripts"))
import hyperopt_common as hc
from src.tabu.tabu_centrality import guided_tabu
from src.utils.objective import max_fixed_points, permutation_matrix, symmetry_metrics

PARAMS = json.loads(os.environ["SYM_AB_PARAMS"])
SEED = int(os.environ.get("SYM_AB_SEED", "42"))
RUNS = int(os.environ.get("SYM_AB_RUNS", "4"))

def one(job):
    idx, name, A = job
    A = np.asarray(A, dtype=float)
    state, s_prime = guided_tabu(
        A,
        iterations=int(PARAMS["iterations"]),
        tenure_lo=PARAMS["tenure_lo_ratio"],
        tenure_hi=PARAMS["tenure_lo_ratio"] + PARAMS["tenure_span"],
        runs=RUNS,
        centrality_type=PARAMS["centrality_type"],
        beta=PARAMS["beta"],
        candidate_fraction=PARAMS["candidate_fraction"],
        weights=PARAMS.get("weights"),
        seed=SEED,
        fp=max_fixed_points(A.shape[0]),
        patience=PARAMS.get("patience"),
        guidance_mode=PARAMS.get("guidance_mode", "both"),
        bias_strength=PARAMS.get("bias_strength", 0.0),
    )
    m = symmetry_metrics(A, permutation_matrix(np.asarray(state), A.shape[0]))
    return idx, name, int(A.shape[0]), float(m["S_prime"]), int(m["fixed_points"])

if __name__ == "__main__":
    entries = enumerate_graphs(os.environ["SYM_AB_DIR"],
                               int(os.environ.get("SYM_AB_LIMIT", "0")),
                               os.environ.get("SYM_AB_INCLUDE", ""))
    done = set(json.loads(os.environ.get("SYM_AB_DONE", "[]")))
    jobs = [(i, name, A) for i, (name, A) in enumerate(entries) if i not in done]
    # imap_unordered, not map: a row is reported the moment its graph is solved.
    with Pool(int(os.environ["SYM_AB_WORKERS"])) as pool:
        for r in pool.imap_unordered(one, jobs):
            print("ROW " + json.dumps(list(r)), flush=True)
'''

# Both the parent and the worker have to walk the graphs in exactly the same
# order, or a resumed run would attribute a cached row to the wrong graph. One
# definition, injected into the worker source.
ENUMERATE = r'''
import re as _re
def enumerate_graphs(directory, limit=0, include=""):
    """(name, A) for every graph, in the order the tuning searches see them.

    `include` is a regex on the file stem, applied *before* the stride, so a
    subset of one family is spread over that family's cells rather than over the
    whole test set.
    """
    entries = [(os.path.basename(p).replace(".p", ""), k, A)
               for p, k, A in hc.iter_graphs(hc.get_all_files(dir=directory))]
    if include:
        pat = _re.compile(include)
        entries = [e for e in entries if pat.search(e[0])]
    if limit:
        entries = entries[::max(1, len(entries) // limit)][:limit]
    return [(stem + ":" + str(k), A) for stem, k, A in entries]
'''
WORKER = WORKER.replace("PARAMS = json.loads", ENUMERATE + "\nPARAMS = json.loads")


def partial_path(out, control):
    base = os.path.join(PROJECT_ROOT, out)
    return os.path.join(os.path.dirname(base),
                        os.path.basename(base).rsplit(".", 1)[0] + f".{control}.partial.csv")


def read_partial(out, control):
    """{idx: (name, n, sprime, fp)} already computed for this arm."""
    path = partial_path(out, control)
    rows = {}
    if not os.path.exists(path):
        return rows
    with open(path) as fh:
        for line in fh:
            f = line.rstrip("\n").split(",")
            if len(f) != 5 or f[0] == "idx":
                continue          # header, or a row torn by a kill mid-write
            try:
                rows[int(f[0])] = (f[1], int(f[2]), float(f[3]), int(f[4]))
            except ValueError:
                continue
    return rows


def run_control(control, params, args, workers=None):
    workers = workers or args.workers
    if control == "knobs_off":
        params = dict(params, **KNOBS_OFF)
        control_env = "real"        # the matrices are real; nothing reads them
    else:
        control_env = control
    done = read_partial(args.out, control)
    path = partial_path(args.out, control)
    if done:
        print(f"  {control:9s} resuming, {len(done)} graphs already done", flush=True)
    env = dict(
        os.environ,
        SYM_ROOT=PROJECT_ROOT,
        SYM_GUIDANCE_CONTROL=control_env,
        SYM_AB_PARAMS=json.dumps(params),
        SYM_AB_WORKERS=str(workers),
        SYM_AB_DIR=args.dir,
        SYM_AB_LIMIT=str(args.limit),
        SYM_AB_INCLUDE=args.include,
        SYM_AB_SEED=str(args.seed),
        SYM_AB_RUNS=str(args.runs),
        SYM_AB_DONE=json.dumps(sorted(done)),
    )
    t0, n_new = time.time(), 0
    new_file = not os.path.exists(path)
    with open(path, "a") as fh:
        if new_file:
            fh.write("idx,graph,n,sprime,fp\n")
            fh.flush()
        proc = subprocess.Popen([sys.executable, "-c", WORKER], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, cwd=PROJECT_ROOT, bufsize=1)
        for line in proc.stdout:
            if not line.startswith("ROW "):
                continue
            idx, name, n, sp, fp = json.loads(line[4:])
            # %.17g, not %.6f: an arm read back from here is compared against
            # an arm still in memory at full precision, and rounding one side
            # invents differences in the 7th decimal that the paired tests then
            # report as significant.
            fh.write("%d,%s,%d,%.17g,%d\n" % (idx, name, n, sp, fp))
            fh.flush()            # the point of the exercise: survive a kill
            done[idx] = (name, n, sp, fp)
            n_new += 1
        err = proc.stderr.read()
    if proc.wait():
        raise SystemExit(f"{control} arm failed:\n{err[-3000:]}")
    print("  %-9s %d graphs (%d new) in %6.1f s" % (
        control, len(done), n_new, time.time() - t0), flush=True)
    return done


def wilcoxon(x, y):
    """Paired signed-rank p-value, or None if scipy is unavailable."""
    try:
        from scipy.stats import wilcoxon as w
    except Exception:
        return None
    d = np.asarray(x) - np.asarray(y)
    if not np.any(d):
        return 1.0
    return float(w(x, y, zero_method="zsplit").pvalue)


def report(res, out, write_csv=True):
    """Table + paired tests over the graphs *every* arm has finished."""
    # Only over arms that have actually produced rows: a run predating a newly
    # added arm should still report on the arms it does have.
    arms = [c for c in CONTROLS if res.get(c)]
    missing = [c for c in CONTROLS if c not in arms]
    if missing:
        print("arms with no rows, excluded: %s" % ", ".join(missing))
    if not arms:
        print("nothing to report")
        return
    shared = sorted(set.intersection(*(set(res[c]) for c in arms)))
    if not shared:
        print("no graph is finished in all four arms yet")
        return
    partial = {c: len(res[c]) - len(shared) for c in arms}
    names = [res[arms[0]][i][0] for i in shared]
    ns = np.array([res[arms[0]][i][1] for i in shared])
    sp = {c: np.array([res[c][i][2] for i in shared]) for c in arms}
    fp = {c: np.array([res[c][i][3] for i in shared]) for c in arms}

    if write_csv:
        path = os.path.join(PROJECT_ROOT, out)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            fh.write("graph,n," + ",".join(f"sprime_{c},fp_{c}" for c in arms) + "\n")
            for j, name in enumerate(names):
                fh.write("%s,%d," % (name, ns[j]) + ",".join(
                    "%.6f,%d" % (sp[c][j], fp[c][j]) for c in arms) + "\n")

    if any(partial.values()):
        print("\ninterim: %d graphs matched in all arms (ahead: %s)" % (
            len(shared), ", ".join("%s +%d" % (c, partial[c])
                                   for c in arms if partial[c])))
    print("\n%-10s %10s %10s %10s %8s" % ("", "mean S'", "median", "mean F/n", "wins"))
    for c in arms:
        wins = int(np.sum([sp[c][j] == min(sp[d][j] for d in arms)
                           for j in range(len(shared))]))
        print("%-10s %10.5f %10.5f %10.3f %8d" % (
            c, sp[c].mean(), np.median(sp[c]), (fp[c] / ns).mean(), wins))

    print("\npaired, over %d graphs:" % len(shared))
    for a, b in (("real", "shuffled"), ("shuffled", "uniform_fp"),
                 ("uniform_fp", "uniform"), ("real", "uniform"),
                 ("real", "knobs_off"), ("uniform", "knobs_off")):
        if a not in arms or b not in arms:
            continue
        d = sp[b] - sp[a]
        p = wilcoxon(sp[a], sp[b])
        print("  %-8s vs %-8s: %s better on %3d/%3d, mean gap %+.2f%%%s" % (
            a, b, a, int((d > 0).sum()), len(d), 100 * d.mean() / sp[b].mean(),
            "" if p is None else ", Wilcoxon p=%.3g" % p))

    print("\nby size:")
    for n in sorted(set(ns.tolist())):
        m = ns == n
        print("  n=%-4d (%3d)  " % (n, int(m.sum())) + "  ".join(
            "%s=%.5f" % (c, sp[c][m].mean()) for c in arms))
    if write_csv:
        print("\nwrote %s" % out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", default="tabu_centrality")
    ap.add_argument("--dir", default="data/training/")
    ap.add_argument("--limit", type=int, default=0,
                    help="evenly spaced subset; 0 uses every graph")
    ap.add_argument("--include", default="",
                    help="regex on the file stem, applied before --limit, e.g. "
                         r"'LRM_ER.*rew[123]' for the rewired LRM cells only")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/guidance_control_ab.csv")
    ap.add_argument("--only", default="",
                    help="comma-separated arms to run; the rest are read from "
                         "their partial files. Use when adding an arm to a "
                         "finished run, so the cores go to the arm with work")
    ap.add_argument("--report", action="store_true",
                    help="read the .partial.csv files and print, running nothing; "
                         "safe to call while a run is in flight")
    args = ap.parse_args()

    if args.report:
        report({c: read_partial(args.out, c) for c in CONTROLS},
               args.out, write_csv=False)
        return

    if args.workers is None:
        from src.utils.cluster import available_cores
        args.workers = available_cores()

    params, source = load_params(args.method)
    print(f"method  : {args.method}")
    print(f"params  : {source}")
    print(f"        : {params}")
    print(f"graphs  : {args.dir}"
          + (f" matching /{args.include}/" if args.include else "")
          + (f" (subset of {args.limit})" if args.limit else ""))
    print(f"workers : {args.workers}   runs/graph: {args.runs}   seed: {args.seed}\n")

    # Concurrently, one thread per arm, splitting the cores four ways rather
    # than running the arms back to back. Same total work, but every arm
    # advances together, so `--report` has graphs matched in all four from the
    # first minute instead of only after the third arm ends.
    todo = [c.strip() for c in args.only.split(",") if c.strip()] or list(CONTROLS)
    unknown = set(todo) - set(CONTROLS)
    if unknown:
        raise SystemExit(f"unknown arm(s): {sorted(unknown)}")
    res = {c: read_partial(args.out, c) for c in CONTROLS if c not in todo}
    errors = []
    per_arm = max(1, args.workers // len(todo))  # arms run concurrently

    def go(control):
        try:
            res[control] = run_control(control, params, args, workers=per_arm)
        except BaseException as exc:      # SystemExit included
            errors.append((control, exc))

    threads = [threading.Thread(target=go, args=(c,)) for c in todo]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise SystemExit("\n".join(f"{c}: {e}" for c, e in errors))

    report(res, args.out)


if __name__ == "__main__":
    main()
