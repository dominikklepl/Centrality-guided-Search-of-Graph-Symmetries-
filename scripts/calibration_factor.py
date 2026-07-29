"""Measure how much faster or slower this machine is than the V1 hardware.

The budget-matched experiment gives SA/SGSA/QSA/BASIN the wall-clock time that
SGGA spent on the same graph. Those SGGA timings come from the V1 runs, whose
hardware is not recorded (that gap is repro-01). Rescaling every budget by a
measured factor makes the comparison independent of that.

The factor is measured with SA, not SGGA: SA runs the whole test set in under
two hours, uses the same code path and the same ``Total_Time`` definition as
every other method, and the ratio of interest is a property of the machine, not
of the algorithm.

    factor = median over graphs of  ( this machine's SA Total_Time
                                    / V1's SA Total_Time )

factor > 1 means this machine is slower, so the SGGA budgets should be scaled
up by the same amount to represent the same amount of computation.

Inputs
    solutions_calib/annealing/*/annealing_time_*.csv   (fresh run, this machine)
    results/combined_results.csv                       (V1, committed)
Output
    runs/budget/calibration.json
"""

import argparse
import csv
import glob
import json
import os
import statistics

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_fresh(calib_dir):
    """{(graph_name, graph_index): total_time} from a fresh annealing run."""
    out = {}
    pattern = os.path.join(PROJECT_ROOT, calib_dir, "annealing", "*",
                           "annealing_time_*.csv")
    for path in sorted(glob.glob(pattern)):
        graph_name = os.path.basename(path)[len("annealing_time_"):-len(".csv")]
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle):
                out[(graph_name, int(row["Graph_Index"]))] = float(row["Total_Time"])
    return out


def read_v1(results_csv):
    """{(graph_name, graph_index): total_time} for V1 annealing."""
    out = {}
    with open(os.path.join(PROJECT_ROOT, results_csv), newline="") as handle:
        for row in csv.DictReader(handle):
            if row["optimization_method"] != "annealing":
                continue
            # source_file looks like annealing_time_<graph name>.csv
            name = row["source_file"]
            prefix, suffix = "annealing_time_", ".csv"
            if not (name.startswith(prefix) and name.endswith(suffix)):
                continue
            key = (name[len(prefix):-len(suffix)], int(row["Graph_Index"]))
            out[key] = float(row["Total_Time"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calib-dir", default="solutions_calib")
    parser.add_argument("--results-csv", default="results/combined_results.csv")
    parser.add_argument("--out", default="runs/budget/calibration.json")
    args = parser.parse_args()

    fresh, v1 = read_fresh(args.calib_dir), read_v1(args.results_csv)
    shared = sorted(set(fresh) & set(v1))
    if not shared:
        raise SystemExit(
            f"no graphs in common between {args.calib_dir} and {args.results_csv}; "
            "did the calibration run finish and write timing CSVs?")

    ratios = [fresh[key] / v1[key] for key in shared if v1[key] > 0]
    by_size = {}
    for key in shared:
        if v1[key] <= 0:
            continue
        # graph names embed the node count as nNodes<N>
        token = [part for part in key[0].split("_") if part.startswith("nNodes")]
        size = token[0][len("nNodes"):] if token else "unknown"
        by_size.setdefault(size, []).append(fresh[key] / v1[key])

    payload = {
        "factor": statistics.median(ratios),
        "mean": statistics.fmean(ratios),
        "n_graphs": len(ratios),
        "per_size_median": {size: statistics.median(values)
                            for size, values in sorted(by_size.items())},
        "method_used": "annealing",
        "note": ("median of (this machine's SA Total_Time / V1's SA Total_Time); "
                 ">1 means this machine is slower and SGGA budgets scale up"),
    }

    out_path = os.path.join(PROJECT_ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as handle:
        json.dump(payload, handle, indent=2)

    print(json.dumps(payload, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
