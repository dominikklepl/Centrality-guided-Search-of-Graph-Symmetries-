#!/usr/bin/env python3
"""The `SYM_GUIDANCE_CONTROL` four-arm ablation, on the benchmark networks.

`scripts/guidance_control_ab.py` asks the same question of the *training* corpus,
where every graph is solved once and the fixed-point count is capped at 0.25n.
Neither shape fits here. The benchmark networks are one graph each, so the
distribution comes from restarts; and the cap forbids the very automorphisms
these networks have -- jazz's is F = 184 of 198 -- so the arm has to be the
uncapped one, `fp = n - 2`, exactly as `pbs/submit_bench.sh` runs it.

What the contrast buys over the guided-vs-unguided comparison already in
`results/bench_summary.csv`: that comparison moves two things at once, the
information *and* the code path (different restart structure, different random
stream, and for SA a move filter that excludes fixed-point-creating swaps). The
four arms here hold the code path fixed and move only the information:

    real        the centralities as published
    shuffled    the same values on the wrong nodes
    uniform_fp  flat centralities, fixed-point mechanism kept
    uniform     flat centralities, fixed-point mechanism off -- inert, but still
                the guided code path with the guided restart count

so `uniform_fp` - `uniform` isolates the fixed-point repulsion and
`real` - `uniform_fp` isolates the centrality information. The mechanism differs
by family and that is the point: for tabu it is the zeroed diagonal of the
similarity matrix, for SA it is the move-level exclusion in
`SymmetryAproximator.move` (SA's diagonal *rewards* a fixed point, so the
diagonal cannot be what suppresses them there).

Scored the way the benchmarks are, with the same ground truth: S', F, orbit
recovery, and `twin_nodes_to_fix`, the exact distance to the nearest element of
the twin subgroup -- the graded distance that is defined on all three networks,
unlike `nodes_to_fix`, which needs the group enumerated.

Rows stream to `<out>.<arm>.partial.csv` as each restart lands, at full
precision, so a killed run resumes and `--report` can be called mid-run.

    python scripts/guidance_control_bench.py --method tabu_centrality \
        --networks JAZZ PDZ --restarts 20 --workers 16
"""
import argparse
import csv
import glob
import json
import os
import pickle
import subprocess
import sys
import tempfile
import threading

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from scripts.benchmark_ground_truth import twin_distance  # noqa: E402
from src.utils.automorphisms import lower_bound_from_twins  # noqa: E402
from src.utils.objective import permutation_matrix, symmetry_metrics  # noqa: E402

CONTROLS = ("real", "shuffled", "uniform_fp", "uniform")
GRAPH_ROOT = "data/real/graphs/BENCH"
#: The parameter pickle each guided arm loads, keyed by the solutions-tree name
#: the benchmark tables use, so a row here and a row there mean the same arm.
PARAM_DIR = {"tabu_centrality": "tabu_centrality",
             "annealing_centrality": "sa_centrality"}
FIELDS = ["network", "method", "control", "restart", "seed", "n",
          "S", "S_prime", "D", "fixed_points", "exact",
          "orbit_recovery", "twin_nodes_to_fix"]


def load_network(name):
    directory = os.path.join(PROJECT_ROOT, GRAPH_ROOT, name)
    path = sorted(glob.glob(os.path.join(directory, "*.p")))[0]
    with open(path, "rb") as fh:
        A = pickle.load(fh)[0]
    with open(os.path.join(directory, f"{name}_automorphisms.json")) as fh:
        record = json.load(fh)
    orbits = np.asarray(record["orbits"], dtype=int)
    _, classes = lower_bound_from_twins(A)
    twin_label = np.full(A.shape[0], -1, dtype=int)
    for k, members in enumerate(classes):
        twin_label[np.asarray(members, dtype=int)] = k
    return np.asarray(A, dtype=float), orbits, twin_label


def load_params(method):
    path = os.path.join(PROJECT_ROOT, "hyperparameters",
                        f"{PARAM_DIR[method]}_hyperopt", "best_params.pkl")
    with open(path, "rb") as fh:
        return dict(pickle.load(fh))


# One child process per (method, network, control): SYM_GUIDANCE_CONTROL is read
# at import time, so a single process cannot hold two arms at once. The child
# emits one ROW line per restart as it lands rather than returning a block.
WORKER = r'''
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.environ["SYM_ROOT"])
from src.utils.objective import permutation_matrix, symmetry_metrics

PARAMS = json.loads(os.environ["SYM_GCB_PARAMS"])
METHOD = os.environ["SYM_GCB_METHOD"]
# The adjacency goes through a file, not the environment: an env var is capped
# at MAX_ARG_STRLEN (128 KiB) and netscience's 379x379 JSON is ~290 KiB, which
# raised OSError [Errno 7] at Popen rather than anywhere informative.
A = np.load(os.environ["SYM_GCB_A_PATH"]).astype(float)
N = A.shape[0]
# Uncapped, i.e. V1's setting and the one `submit_bench.sh` uses: `fp = n - 2`
# bars the identity and nothing else. The 0.25n cap would forbid every exact
# automorphism these networks have.
FP = N - 2


def one(restart):
    # The restart index is the seed, so arm k's restart i starts from the same
    # random stream in every control -- the information is the only thing that
    # moves between arms.
    seed = 42 + restart
    np.random.seed(seed)
    import random as _random
    _random.seed(seed)
    if METHOD == "tabu_centrality":
        from src.tabu.tabu_centrality import guided_tabu
        state, _ = guided_tabu(
            A,
            iterations=int(PARAMS["iterations"]),
            tenure_lo=PARAMS["tenure_lo_ratio"],
            tenure_hi=PARAMS["tenure_lo_ratio"] + PARAMS["tenure_span"],
            runs=PARAMS.get("runs", 4),
            centrality_type=PARAMS["centrality_type"],
            beta=PARAMS["beta"],
            candidate_fraction=PARAMS["candidate_fraction"],
            weights=PARAMS.get("weights"),
            seed=seed,
            fp=FP,
            patience=PARAMS.get("patience"),
            guidance_mode=PARAMS.get("guidance_mode", "both"),
            bias_strength=PARAMS.get("bias_strength", 0.0),
        )
    else:
        from src.annealing.sa_eigenvector_two_step import annealing
        state, _ = annealing(
            A,
            steps=int(PARAMS["steps"]),
            patience=PARAMS.get("patience"),
            temp=PARAMS["temp"],
            runs=PARAMS.get("runs", 4),
            division_constant=PARAMS["division_constant"],
            probability_constant=PARAMS["probability_constant"],
            centrality_type=PARAMS.get("centrality_type", "all"),
            weights=PARAMS.get("weights"),
            fp=FP,
        )
    perm = np.asarray(state, dtype=int)
    m = symmetry_metrics(A, permutation_matrix(perm, N))
    return restart, seed, float(m["S"]), float(m["S_prime"]), float(m["D"]), \
        int(m["fixed_points"]), perm.tolist()


if __name__ == "__main__":
    todo = json.loads(os.environ["SYM_GCB_TODO"])
    with Pool(int(os.environ["SYM_GCB_WORKERS"])) as pool:
        for r in pool.imap_unordered(one, todo):
            print("ROW " + json.dumps(list(r)), flush=True)
'''


def partial_path(out, method, network, control):
    base = os.path.join(PROJECT_ROOT, out)
    stem = os.path.basename(base).rsplit(".", 1)[0]
    return os.path.join(os.path.dirname(base),
                        f"{stem}.{method}.{network}.{control}.partial.csv")


def read_partial(path):
    rows = {}
    if not os.path.exists(path):
        return rows
    with open(path) as fh:
        for row in csv.DictReader(fh):
            rows[int(row["restart"])] = row
    return rows


def run_arm(method, network, control, params, A, orbits, twin_label,
            restarts, workers, out):
    path = partial_path(out, method, network, control)
    have = read_partial(path)
    todo = [i for i in range(restarts) if i not in have]
    if not todo:
        return list(have.values())

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    handle = open(path, "a", newline="")
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    if new:
        writer.writeheader()
        handle.flush()

    a_handle = tempfile.NamedTemporaryFile(suffix=".npy", delete=False)
    a_path = a_handle.name
    a_handle.close()
    np.save(a_path, A.astype(np.int8))

    env = dict(os.environ)
    env.update(
        SYM_ROOT=PROJECT_ROOT,
        SYM_GUIDANCE_CONTROL=control,
        SYM_GCB_METHOD=method,
        SYM_GCB_PARAMS=json.dumps(params),
        SYM_GCB_A_PATH=a_path,
        SYM_GCB_TODO=json.dumps(todo),
        SYM_GCB_WORKERS=str(workers),
    )
    identity = np.arange(A.shape[0])
    orbit_sizes = np.bincount(orbits, minlength=int(orbits.max()) + 1)
    in_nontrivial = orbit_sizes[orbits] > 1

    proc = subprocess.Popen([sys.executable, "-c", WORKER], env=env,
                            stdout=subprocess.PIPE, stderr=None, text=True)
    for line in proc.stdout:
        if not line.startswith("ROW "):
            continue
        restart, seed, S, S_prime, D, fps, perm = json.loads(line[4:])
        perm = np.asarray(perm, dtype=int)
        moved = perm != identity
        inside = orbits[perm] == orbits
        recovery = (float(np.mean(moved[in_nontrivial] & inside[in_nontrivial]))
                    if in_nontrivial.any() else float("nan"))
        row = dict(network=network, method=method, control=control,
                   restart=restart, seed=seed, n=int(A.shape[0]),
                   S=repr(S), S_prime=repr(S_prime), D=repr(D),
                   fixed_points=fps,
                   exact=int(D == 0.0 and not np.array_equal(perm, identity)),
                   orbit_recovery=repr(recovery),
                   twin_nodes_to_fix=twin_distance(perm, twin_label))
        writer.writerow(row)
        handle.flush()
        have[restart] = row
        print(f"  [{network}/{method}/{control}] restart {restart}: "
              f"S'={S_prime:.6f} F={fps} d_twin={row['twin_nodes_to_fix']}",
              flush=True)
    proc.wait()
    handle.close()
    os.unlink(a_path)
    if proc.returncode != 0:
        raise SystemExit(f"{control} arm exited {proc.returncode}")
    return list(have.values())


def report(out, method, networks, restarts):
    import pandas as pd
    frames = []
    for network in networks:
        for control in CONTROLS:
            rows = read_partial(partial_path(out, method, network, control))
            if rows:
                frames.append(pd.DataFrame(list(rows.values())))
    if not frames:
        print("nothing to report yet")
        return
    df = pd.concat(frames, ignore_index=True)
    for col in ("S_prime", "orbit_recovery"):
        df[col] = df[col].astype(float)
    for col in ("fixed_points", "twin_nodes_to_fix", "exact", "n"):
        df[col] = df[col].astype(int)
    df["fp_share"] = df["fixed_points"] / df["n"]
    # Paired on the restart index: every arm ran restart i from the same seed,
    # so the contrast is within-restart and the medians below are of matched
    # runs, not of two independent samples.
    summary = (df.groupby(["network", "control"])
                 .agg(runs=("restart", "count"),
                      exact_rate=("exact", "mean"),
                      median_sprime=("S_prime", "median"),
                      best_sprime=("S_prime", "min"),
                      median_fp_share=("fp_share", "median"),
                      mean_orbit_recovery=("orbit_recovery", "mean"),
                      min_d_twin=("twin_nodes_to_fix", "min"),
                      median_d_twin=("twin_nodes_to_fix", "median"))
                 .reset_index())
    order = {c: i for i, c in enumerate(CONTROLS)}
    summary = summary.sort_values(
        ["network", "control"], key=lambda s: s.map(order) if s.name == "control" else s)
    print(summary.to_string(index=False))
    return df, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="tabu_centrality", choices=sorted(PARAM_DIR))
    ap.add_argument("--networks", nargs="+", default=["JAZZ", "PDZ", "NETSCIENCE"])
    ap.add_argument("--controls", nargs="+", default=list(CONTROLS), choices=CONTROLS)
    ap.add_argument("--restarts", type=int, default=20)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() // 2))
    ap.add_argument("--out", default="results/guidance_control_bench.csv")
    ap.add_argument("--report", action="store_true",
                    help="print the comparison over what is on disk and exit")
    args = ap.parse_args()

    if args.report:
        report(args.out, args.method, args.networks, args.restarts)
        return

    params = load_params(args.method)
    print(f"{args.method}: {params}")
    for network in args.networks:
        A, orbits, twin_label = load_network(network)
        print(f"{network}: n={A.shape[0]} m={int(A.sum() // 2)}")
        for control in args.controls:
            run_arm(args.method, network, control, params, A, orbits,
                    twin_label, args.restarts, args.workers, args.out)
    print()
    out = report(args.out, args.method, args.networks, args.restarts)
    if out is not None:
        df, summary = out
        df.to_csv(os.path.join(PROJECT_ROOT, args.out), index=False)
        summary.to_csv(os.path.join(
            PROJECT_ROOT, args.out.replace(".csv", "_summary.csv")), index=False)
        print(f"\nwrote {args.out} and its summary")


if __name__ == "__main__":
    main()
