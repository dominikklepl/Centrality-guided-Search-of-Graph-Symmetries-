#!/usr/bin/env bash
# Submit the taboo-search arms over the real connectomes, both modalities and
# both fixed-point arms (task card compute-02; the HCP functional half answers
# the "does it recover hemispheric symmetry in FC, and does the symmetry carry
# subject information" pair).
#
# Four solution trees, and they must stay four: is_already_processed() keys on
# the output filename, so an fp=0 result written beside a capped one silently
# makes the runner skip the graph.
#
#   solutions_real_v2/      SC, fp <= 0.25n   (exists; jobs 45305/45306 filled
#                                              the regenerated 5% and new 10%)
#   solutions_real_v2_fp0/  SC, fp = 0        (this script)
#   solutions_real_fc/      FC, fp <= 0.25n   (this script)
#   solutions_real_fc_fp0/  FC, fp = 0        (this script)
#
# Why the fp=0 arm exists at all: S' = D / (n(n-1) - F(F-1)) rewards fixed
# points, so a solution that freezes 22 of 90 nodes only has to explain the
# other 68. On FC that route wins at every density (pilot), which *hides* the
# hemispheric question -- a search free to collect fixed points never has to look
# for pi_LR. With fp=0 the question is asked directly: among permutations that
# move every node, is pi_LR the best approximate symmetry of a connectome? The
# two arms are never pooled in one narrative; in fp=0 the homologue-rate support
# differs structurally.
#
# Sizing. 5 recorded restarts at the tuned budget is ~85 s per graph per arm at
# n=90, so one (method, fp arm) FC job over all four densities is 4184 graphs ~
# 99 core-hours ~ 3.1 h on the 32 cores the runner actually uses. Six jobs total
# (4 FC + 2 SC), which is the right shape here: the cap is on *chunks*, not
# cores, and it is server-wide at 12, so a job that genuinely uses 32 cores
# should ask for 32 and there is nothing to gain from splitting the same work
# into 16 chunks that then queue behind each other. `--by-density` does shard
# that way if a slot shortage makes shorter jobs preferable.
#
# Runs resume -- the runners skip graphs that already have output -- so a
# walltime kill costs a resubmission, not a restart.
#
# Run ON umbriel, after rsyncing data/real/graphs/FC/ and the scripts:
#   bash pbs/submit_real_fc.sh                    # dry run, prints every qsub
#   bash pbs/submit_real_fc.sh --go               # submit
#   bash pbs/submit_real_fc.sh --go fc            # only the FC jobs
#   bash pbs/submit_real_fc.sh --go sc            # only the SC fp=0 jobs
#   bash pbs/submit_real_fc.sh --go --by-density  # 16 short FC jobs instead of 4

set -euo pipefail
cd "$(dirname "$0")/.."

METHODS=(run_tabu.py run_tabu_hybrid.py)
FC_DENSITIES=(5 10 15 40)

GO=0
ONLY="all"
BY_DENSITY=0
for arg in "$@"; do
    case "$arg" in
        --go) GO=1 ;;
        --by-density) BY_DENSITY=1 ;;
        fc|sc) ONLY="$arg" ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

submit() {
    if [[ "$GO" -eq 1 ]]; then
        "$@"
    else
        echo "$*"
    fi
}

n=0

if [[ "$ONLY" == "all" || "$ONLY" == "fc" ]]; then
    # One job per (method, fp arm), all four densities inside it, unless
    # --by-density shards it further. The capped arm passes no EXTRA, so the
    # runner uses the tuned 0.25n cap.
    if [[ "$BY_DENSITY" -eq 1 ]]; then
        SHARDS=("${FC_DENSITIES[@]}")
        WALLTIME=04:00:00
    else
        SHARDS=("")
        WALLTIME=08:00:00
    fi
    for method in "${METHODS[@]}"; do
        for density in "${SHARDS[@]}"; do
            submit qsub -q qprodu -l "walltime=$WALLTIME" \
                -v "RUNNER=$method,GRAPHTYPE=FC,OUTDIR=solutions_real_fc,RESTARTS=5${density:+,DENSITY=$density}" \
                pbs/run_real_sc.pbs
            submit qsub -q qprodu -l "walltime=$WALLTIME" \
                -v "RUNNER=$method,GRAPHTYPE=FC,OUTDIR=solutions_real_fc_fp0,RESTARTS=5${density:+,DENSITY=$density},EXTRA=--max-fixed-points 0" \
                pbs/run_real_sc.pbs
            n=$((n + 2))
        done
    done
fi

if [[ "$ONLY" == "all" || "$ONLY" == "sc" ]]; then
    # SC is 88 subjects over 8 graph sets, ~2 core-hours per method, so it is one
    # job per method with every density in it.
    for method in "${METHODS[@]}"; do
        submit qsub -q qprodu -l walltime=04:00:00 \
            -v "RUNNER=$method,GRAPHTYPE=SC,OUTDIR=solutions_real_v2_fp0,RESTARTS=5,EXTRA=--max-fixed-points 0" \
            pbs/run_real_sc.pbs
        n=$((n + 1))
    done
fi

if [[ "$GO" -eq 1 ]]; then
    echo "submitted $n job(s)"
    echo "watch with: qstat -u \$USER"
else
    echo
    echo "$n job(s) (dry run). Re-run with --go to submit."
fi
