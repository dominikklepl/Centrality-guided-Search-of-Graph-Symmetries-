#!/usr/bin/env bash
# Submit GA and SGGA over the synthetic test set and the SC connectomes, sharded.
#
# Every other reported method runs its whole set inside one 32-core chunk. The GA
# family cannot: islands() opens NUM_ISLANDS=10 workers per restart, so a 32-core
# chunk runs three restarts at a time and nothing else, and one pass over the test
# set is ~226 h of wall time. Sharding over graphs is the only axis available --
# the shards are disjoint and each writes only its own graphs' files, so they run
# concurrently against one OUTDIR.
#
#   bash pbs/submit_ga_runs.sh                          # dry run, test set, both arms
#   bash pbs/submit_ga_runs.sh --go --target test
#   bash pbs/submit_ga_runs.sh --go --target sc
#   bash pbs/submit_ga_runs.sh --go --arms run_genetic.py --shards 10
#
# MEASURED COST (2026-08-11, one restart, one graph, islands=10 on 16 cores;
# subtract ~8 s of interpreter start-up from each):
#
#     n=20   33 s      n=50   61 s      n=100  134-165 s
#
# These numbers are the tuned cost, not a defaults-only proxy: hyperopt_ga pins
# N=90 and steps=100 in FIXED, so the search moves pcx/pmut/elite_frac/tournament
# only, none of which changes the work per generation. So this sizing survives the
# 200-trial searches finishing.
#
# From that, at RESTARTS=5 with restart_workers() = min(5, 32/10) = 3, i.e. two
# waves of restarts per graph:
#
#     test set  4400 graphs (400 at n=20, 2000 at n=50, 2000 at n=100)  ~226 h
#     SC        704 graphs  (88 subjects x 8 graph sets, all n=90)      ~57 h
#
# Ten shards therefore land at ~23 h and ~6 h respectively, which is why the test
# set gets qprodu's full 48 h and SC gets 24 h. Both have ~2x margin on a slower
# core, and a walltime kill is recoverable regardless: the runners skip graphs
# that already have results in $OUTDIR, so a resubmission resumes.
#
# Shard balance is exact on the test set and near-exact on SC. run_genetic.py
# assigns graph *pos* -- its position in the global enumeration across all sorted
# graph types and files, not its position in the not-yet-done list -- to shard
# pos % NUM_TASKS, so the assignment survives a resume. Verified 2026-08-11 at
# NUM_TASKS=10 against a fresh SOLUTIONS_DIR:
#
#     test  "Shard i/10 of 4400 graphs" -> 440 scheduled, every i
#     SC    "Shard i/10 of  704 graphs" -> 71 for i in 0..3, 70 for i in 4..9
#
# THREE THINGS THIS SCRIPT EXISTS TO GET RIGHT, all of which a hand-written qsub
# loop has already got wrong at least once in this repo:
#
#   * --restarts 5. The GA runners default to 3 where every other reported method
#     defaults to 5, and pbs/run_method.pbs does not pass --restarts at all. A GA
#     column at 3 restarts against everyone else's 5 is a budget comparison.
#   * --parallel. Without it the runner does one restart at a time and the job is
#     3x longer on the same 32 cores.
#   * the tuned pickle must exist. run_genetic{,_centrality}.py call
#     apply_tuned_ga_params(), which WARNS and falls back to the shipped defaults
#     on a missing pickle rather than failing -- the silent-untuned case. Gated
#     below; --force-untuned overrides for a deliberate defaults probe.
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
ARMS=(run_genetic.py run_genetic_centrality.py)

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

case "$TARGET" in
    test)
        PBS_SCRIPT=pbs/run_method.pbs
        OUTDIR=solutions_v2
        WALLTIME=48:00:00
        # run_method.pbs passes neither --restarts nor --parallel, so both go in EXTRA.
        EXTRA="--restarts $RESTARTS --parallel"
        DESC="synthetic test set (4400 graphs)"
        ;;
    sc)
        PBS_SCRIPT=pbs/run_real_sc.pbs
        OUTDIR=solutions_real_v2
        WALLTIME=24:00:00
        # run_real_sc.pbs passes --restarts itself, via the RESTARTS variable.
        EXTRA="--parallel"
        DESC="SC connectomes (704 graphs, capped fp arm)"
        ;;
    *)
        echo "--target must be test or sc" >&2; exit 2 ;;
esac

if ! [[ "$SHARDS" =~ ^[0-9]+$ ]] || [[ "$SHARDS" -lt 1 ]]; then
    echo "--shards must be a positive integer" >&2; exit 2
fi

# The hyperparameter directory stem is not the runner's name.
declare -A PARAM_KEY=(
    [run_genetic.py]=ga
    [run_genetic_centrality.py]=ga_cg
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
    key="${PARAM_KEY[$arm]:-}"
    if [[ -z "$key" ]]; then
        echo "refusing $arm: not a GA runner (--num-tasks is implemented only in" \
             "run_genetic.py and run_genetic_centrality.py)" >&2
        exit 3
    fi
    if [[ "$FORCE_UNTUNED" -eq 0 ]] && [[ ! -f "hyperparameters/${key}_hyperopt/best_params.pkl" ]]; then
        echo "skip $arm: hyperparameters/${key}_hyperopt/best_params.pkl does not exist" \
             "yet (200-trial search not finished); --force-untuned to override" >&2
        skipped=$((skipped + SHARDS))
        continue
    fi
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
