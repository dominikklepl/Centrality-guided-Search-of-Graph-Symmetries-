#!/usr/bin/env bash
# Submit the 20-restart real-connectome sweep to umbriel (task card compute-02).
#
# One job per method, each covering all nine graph sets (5/15/40% thresholded,
# OMST, OMSTk1/2/4/7/15) x 88 subjects -- 792 graphs per method.
#
# Why one fat job per method rather than one per (method, density): the umbriel
# per-user cap counts *chunks*, not cores (12 server-wide, qlong capped at 10).
# A select=1:ncpus=32 job costs exactly the same against that cap as an ncpus=8
# one, so splitting by density would burn 36 chunk-slots to do the same work and
# would crowd other group members off the server for no gain. run_real_sc.pbs
# already enumerates every pickle in the tree when DENSITY is unset.
#
# Everything lands in solutions_real_r20/, NOT solutions_real/: is_already_processed()
# keys on the output filename, so writing into the existing tree would silently
# skip every graph that already has a 5-restart result and leave a mixed-budget
# table. Separate trees also preserve the 5-restart runs for comparison.
#
# Run this ON umbriel (there is no qsub locally), after rsyncing the repo:
#   rsync -avhP --exclude='.git/' --exclude='.venv/' --exclude='venv/' \
#       --exclude='__pycache__/' ./ umbriel:~/projects/finding-graph-symmetries/
#
# Usage:
#   bash pbs/submit_real_r20.sh                    # dry run, show the qsubs
#   bash pbs/submit_real_r20.sh --go               # submit the four methods
#   bash pbs/submit_real_r20.sh --go --with-basin  # add BASIN (see below)
#   bash pbs/submit_real_r20.sh --go basin         # BASIN alone, later
#
# BASIN is excluded by default: its _sprime Optuna study is still running on
# umbriel, so a job started now would load whichever best_params.pkl happened to
# be on disk and would have to be thrown away and rerun.
#
# GA and SGGA are not here at all. At 20 restarts over all nine sets they come to
# roughly 72 000 core-hours (~93 node-days) for the pair, from the SGGA
# calibration of 816 s per restart across 10 islands. Scope them to a few graph
# sets once the cheap-method results show which densities matter.

set -euo pipefail
cd "$(dirname "$0")/.."

METHODS=(run_random.py run_qsa.py run_annealing.py run_annealing_centrality.py)

GO=0
ONLY=""
for arg in "$@"; do
    case "$arg" in
        --go)         GO=1 ;;
        --with-basin) METHODS+=(run_basin.py) ;;
        *)            ONLY="$arg" ;;
    esac
done

n=0
for m in "${METHODS[@]}"; do
    if [[ -n "$ONLY" && "$m" != *"$ONLY"* ]]; then
        continue
    fi
    n=$((n + 1))
    cmd=(qsub -v "RUNNER=$m,OUTDIR=solutions_real_r20,RESTARTS=20,SUFFIX=_sprime" pbs/run_real_sc.pbs)
    if [[ "$GO" -eq 1 ]]; then
        "${cmd[@]}"
    else
        echo "${cmd[*]}"
    fi
done

if [[ "$GO" -eq 1 ]]; then
    echo "submitted $n job(s) -> solutions_real_r20/"
    echo "watch with: qstat -u \$USER"
else
    echo
    echo "$n job(s) (dry run). Re-run with --go to submit."
fi
