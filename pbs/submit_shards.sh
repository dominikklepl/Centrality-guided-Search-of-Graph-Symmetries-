#!/usr/bin/env bash
# Fan any method out over the chunk budget, sharded by cell.
#
# The general form of pbs/submit_ga_runs.sh, which this replaces. Every runner
# now takes --num-tasks / --task-index (src.utils.experiment_utils.add_shard_args
# + shard_cells), so a method-targeted experiment -- one method at maximum speed,
# rather than twelve methods sharing one chunk each -- is one command:
#
#   bash pbs/submit_shards.sh --arms run_pso.py                       # dry run
#   bash pbs/submit_shards.sh --go --arms run_pso.py --shards 8
#   bash pbs/submit_shards.sh --go --arms "run_de.py run_de_centrality.py"
#   bash pbs/submit_shards.sh --go --target sc --arms run_qsa.py --shards 4
#
# WHY CELLS, NOT GRAPHS. A shard owns whole `{stem}.p` files. `collect_results.py`
# takes a cell's rows from the `{algo}_time_{stem}.csv` that
# `collect_results_for_file` wrote from the graphs *one invocation* ran, so two
# shards splitting a cell would each overwrite the other with a 1/NUM_TASKS timing
# file and the collected table would hold a fraction of the cell. Assignment is
# `pos % NUM_TASKS` over the sorted enumeration of *all* cells, so it survives a
# resume: the runners skip graphs already in $OUTDIR, and a walltime kill is
# recovered by resubmitting the same command.
#
# CHOOSING --shards. The per-user cap is 12 chunks server-wide (qlong 10), so the
# excess sits in Q and starts as slots free -- oversubscribing is safe, it is just
# slower to drain. One method at 8-10 shards is the shape this script exists for.
#
# WHAT IT GETS RIGHT that a hand-written qsub loop has got wrong in this repo:
#
#   * --restarts. The GA runners default to 3 where every other reported method
#     defaults to 5, and run_method.pbs passes no --restarts at all, so a GA
#     column would silently be a 3-restart budget against everyone else's 5.
#   * --parallel. run_genetic*.py and run_basin*.py parallelise only when asked;
#     the rest parallelise by default and take --no-parallel instead. Passing the
#     wrong one either costs 3x wall time or is rejected outright.
#   * the tuned pickle must exist. Several runners WARN and fall back to shipped
#     defaults on a missing best_params.pkl rather than failing -- the
#     silent-untuned case. Gated below; --force-untuned for a deliberate probe.
#
# GA COST, measured 2026-08-11 (one restart, one graph, islands=10 on 16 cores;
# subtract ~8 s of interpreter start-up): n=20 33 s, n=50 61 s, n=100 134-165 s.
# At RESTARTS=5 with restart_workers() = min(5, 32/10) = 3 that is ~226 h over the
# 4400-graph test set and ~57 h over the 704 SC graphs, i.e. ~23 h and ~6 h at ten
# shards -- which is where the 48 h / 24 h walltimes below come from.
#
# SC runs the CAPPED arm only (F <= 0.25n). The fp=0 arm is TS-family only by
# decision, so there is no OUTDIR=solutions_real_v2_fp0 row here on purpose.

set -euo pipefail
cd "$(dirname "$0")/.."

TARGET=test
SHARDS=10
RESTARTS=5
GO=0
FORCE_UNTUNED=0
ARMS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --go) GO=1 ;;
        --force-untuned) FORCE_UNTUNED=1 ;;
        --target) shift; TARGET="$1" ;;
        --shards) shift; SHARDS="$1" ;;
        --restarts) shift; RESTARTS="$1" ;;
        --arms) shift; read -r -a ARMS <<< "$1" ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

if [[ ${#ARMS[@]} -eq 0 ]]; then
    echo "--arms is required, e.g. --arms run_pso.py or --arms \"run_de.py run_de_centrality.py\"" >&2
    exit 2
fi

case "$TARGET" in
    test)
        PBS_SCRIPT=pbs/run_method.pbs
        OUTDIR=solutions_v2
        WALLTIME=48:00:00
        DESC="synthetic test set (44 cells, 4400 graphs)"
        PASSES_RESTARTS=0        # run_method.pbs does not, so we do
        ;;
    sc)
        PBS_SCRIPT=pbs/run_real_sc.pbs
        OUTDIR=solutions_real_v2
        WALLTIME=24:00:00
        DESC="SC connectomes (8 cells, 704 graphs, capped fp arm)"
        PASSES_RESTARTS=1        # run_real_sc.pbs passes --restarts via RESTARTS
        ;;
    *)
        echo "--target must be test or sc" >&2; exit 2 ;;
esac

if ! [[ "$SHARDS" =~ ^[0-9]+$ ]] || [[ "$SHARDS" -lt 1 ]]; then
    echo "--shards must be a positive integer" >&2; exit 2
fi

# The hyperparameter directory stem is not the runner's name, and for the three
# SA arms it is not even close -- `run_annealing.py` reads `sa_hyperopt/`, not
# `annealing_hyperopt/`, which is a name a gate could get wrong and still look
# right. Each entry below is the literal argument that runner passes to
# `hyperparams_path()` (via its own ALGORITHM/VARIANT constant), read off the
# runner, not inferred from its filename. A runner absent here is refused rather
# than guessed at -- an unlisted name is either a typo or a method outside the
# reported set (aco, the untuned QSA/BASIN hybrids, run_basin_ts which loads two).
declare -A PARAM_KEY=(
    [run_annealing.py]=sa
    [run_annealing_centrality.py]=sa_centrality
    [run_annealing_hybrid.py]=sa_hybrid
    [run_tabu.py]=tabu
    [run_tabu_centrality.py]=tabu_centrality
    [run_tabu_hybrid.py]=tabu_hybrid
    [run_genetic.py]=ga
    [run_genetic_centrality.py]=ga_cg
    [run_pso.py]=pso
    [run_pso_centrality.py]=pso_centrality
    [run_de.py]=de
    [run_de_centrality.py]=de_centrality
    [run_qsa.py]=qsa
    [run_qsa_centrality.py]=qsa_centrality
    [run_basin.py]=basin
    [run_basin_centrality.py]=basin_centrality
    [run_random.py]=                     # no tuning to gate on
)

# Opt-in parallelism: these two do one graph at a time unless told otherwise.
# Everything else uses every core by default and would reject --parallel.
declare -A NEEDS_PARALLEL=(
    [run_genetic.py]=1
    [run_genetic_centrality.py]=1
    [run_basin.py]=1
    [run_basin_centrality.py]=1
)

submit() {
    if [[ "$GO" -eq 1 ]]; then
        "$@"
    else
        echo "$*"
    fi
}

n=0
skipped=0
for arm in "${ARMS[@]}"; do
    if [[ ! -v PARAM_KEY[$arm] ]]; then
        echo "refusing $arm: not a reported runner (add it to PARAM_KEY if it should be)" >&2
        exit 3
    fi
    if [[ ! -f "$arm" ]]; then
        echo "refusing $arm: no such file" >&2
        exit 3
    fi
    key="${PARAM_KEY[$arm]}"
    if [[ -n "$key" ]] && [[ "$FORCE_UNTUNED" -eq 0 ]] \
       && [[ ! -f "hyperparameters/${key}_hyperopt/best_params.pkl" ]]; then
        echo "skip $arm: hyperparameters/${key}_hyperopt/best_params.pkl does not exist" \
             "yet (search unfinished); --force-untuned to override" >&2
        skipped=$((skipped + SHARDS))
        continue
    fi

    EXTRA=""
    [[ "$PASSES_RESTARTS" -eq 0 ]] && EXTRA="--restarts $RESTARTS"
    [[ -v NEEDS_PARALLEL[$arm] ]] && EXTRA="${EXTRA:+$EXTRA }--parallel"

    for i in $(seq 0 $((SHARDS - 1))); do
        if [[ "$TARGET" == "sc" ]]; then
            vars="RUNNER=$arm,GRAPHTYPE=SC,OUTDIR=$OUTDIR,RESTARTS=$RESTARTS"
        else
            vars="RUNNER=$arm,OUTDIR=$OUTDIR"
        fi
        submit qsub -q qprodu -l "walltime=$WALLTIME" \
            -v "${vars},NUM_TASKS=$SHARDS,TASK_INDEX=$i,EXTRA=\"$EXTRA\"" \
            "$PBS_SCRIPT"
        n=$((n + 1))
    done
done

echo
if [[ "$GO" -eq 1 ]]; then
    echo "submitted $n job(s) over $DESC -> $OUTDIR, $skipped skipped as untuned"
    echo "the per-user cap is 12 chunks server-wide; the excess sits in Q and starts as slots free"
    echo "collect with: python scripts/collect_results.py"
else
    echo "$n job(s) (dry run) over $DESC, $skipped skipped as untuned."
    echo "Re-run with --go to submit."
fi
