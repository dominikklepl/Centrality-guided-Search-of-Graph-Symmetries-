"""Write a matched execution-time corpus: the same k graphs of every test cell.

The time columns of `solutions_v2` are not comparable across methods. A runner
writes a cell's `{algo}_time_{stem}.csv` from the `file_results` of *that
invocation*, at the very end of it, so a shard killed by walltime leaves its
finished cells with no timing at all -- which is why `de_centrality` has 6 cells
with a full 100 timing rows, `pso` and `GA-CG` 17 each, and the other twelve
methods 44. `scripts/repair_timing.py` recovers every *reported* column of those
cells from the stored permutations, exactly, but it cannot recover a clock, so it
writes the three time columns NaN behind `Timing_Reconstructed = 1`.

Assembling a matched subset out of what survives was tried first and does not
work: the intersection of the cells where every method has 100 timing rows is
one cell (`MMM_nNodes50_density40_pert8`). So execution
time gets its own corpus instead.

This writes `data/test_timing/`, the same 44 cells under the same stems -- so the
cell identity, and with it the family/size/density ladder the figure is faceted
on, is unchanged -- holding graph indices `0..k-1` of each. Every method then
runs it in one clean invocation against its own solutions tree, where nothing
is skipped and the timing file is therefore always written, and every method is
timed on the *same* graphs rather than on whatever population its shards happened
to finish.

    python scripts/make_timing_subset.py --k 1
    python scripts/make_timing_subset.py --k 3 --out data/test_timing_k3

The stems are the same, so the pickles must never be written into `data/test/`:
`hyperopt_common.load_graphs()` walks the directory, and a truncated cell sitting
beside the real one would silently become the tuning corpus. A separate tree
reached by `SYM_TEST_DIR` is the whole mechanism.

`manifest.json` records the source file's SHA-256 and the kept indices, so the
subset is checkable rather than asserted, and `--verify` re-checks both against
`data/test/` without rewriting anything.
"""

import argparse
import hashlib
import json
import os
import pickle
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cells(test_dir):
    """Every `{graph_type}/{stem}.p` under the split, in sorted order."""
    for graph_type in sorted(os.listdir(test_dir)):
        d = os.path.join(test_dir, graph_type)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name.endswith(".p"):
                yield graph_type, name, os.path.join(d, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="data/test", help="split to subset")
    ap.add_argument("--out", default="data/test_timing", help="tree to write")
    ap.add_argument("--k", type=int, default=1,
                    help="graphs kept per cell, indices 0..k-1 (default 1)")
    ap.add_argument("--verify", action="store_true",
                    help="re-check an existing tree against its manifest, write nothing")
    args = ap.parse_args()

    os.chdir(PROJECT_ROOT)
    if not os.path.isdir(args.source):
        raise SystemExit(f"no such split: {args.source}")

    manifest_path = os.path.join(args.out, "manifest.json")

    if args.verify:
        if not os.path.isfile(manifest_path):
            raise SystemExit(f"no manifest at {manifest_path}")
        with open(manifest_path) as f:
            manifest = json.load(f)
        bad = 0
        for rel, rec in sorted(manifest["cells"].items()):
            src = os.path.join(args.source, rel)
            dst = os.path.join(args.out, rel)
            if not os.path.isfile(dst):
                print(f"MISSING {dst}")
                bad += 1
                continue
            if sha256(src) != rec["source_sha256"]:
                print(f"SOURCE CHANGED {src}")
                bad += 1
                continue
            with open(dst, "rb") as f:
                sub = pickle.load(f)
            with open(src, "rb") as f:
                full = pickle.load(f)
            if sorted(sub) != rec["indices"]:
                print(f"INDICES DIFFER {dst}")
                bad += 1
            elif any(not (sub[i] == full[i]).all() for i in sub):
                print(f"CONTENT DIFFERS {dst}")
                bad += 1
        print(f"{len(manifest['cells'])} cells checked, {bad} problem(s)")
        raise SystemExit(1 if bad else 0)

    manifest = {"source": args.source, "k": args.k, "cells": {}}
    n_cells = 0
    for graph_type, name, src in cells(args.source):
        with open(src, "rb") as f:
            graphs = pickle.load(f)
        # The runners index the loaded object directly (`A = graphs[graph_idx]`),
        # so the subset keeps the source's own container type and its integer
        # keys 0..k-1 rather than renumbering.
        keep = [i for i in range(args.k) if i in graphs]
        if not keep:
            print(f"skip {name}: no graph 0..{args.k - 1}")
            continue
        sub = {i: graphs[i] for i in keep}
        out_dir = os.path.join(args.out, graph_type)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, name), "wb") as f:
            pickle.dump(sub, f)
        manifest["cells"][f"{graph_type}/{name}"] = {
            "indices": keep,
            "n_source": len(graphs),
            "source_sha256": sha256(src),
        }
        n_cells += 1

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    print(f"wrote {n_cells} cells x {args.k} graph(s) to {args.out}")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
