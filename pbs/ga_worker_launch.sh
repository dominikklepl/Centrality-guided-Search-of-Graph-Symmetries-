#!/bin/bash
# Start this chunk's share of the GA graph workers and hold the chunk until the
# leader dismisses them. Launched once per chunk by pbsdsh from
# pbs/hyperopt_ga.pbs; not meant to be run by hand.
#
# Usage: ga_worker_launch.sh <project-dir> <leader-host> <port> <workers>
#
# One worker holds ISLANDS=10 cores whenever it is evaluating a graph, so
# <workers> is ncpus/10 = 3 on a 32-core chunk. The leader chunk runs the same
# three plus the Optuna process, which is idle for all but a few seconds per
# trial -- 31 busy cores out of 32.

set -euo pipefail

PROJECT_DIR="$1"
HOST="$2"
PORT="$3"
WORKERS="$4"

export PROJECT_DIR
# NCPUS is not exported into a pbsdsh task; env.sh only uses it to size pools we
# are not creating here, and the worker count came in as an argument anyway.
source "$PROJECT_DIR/pbs/env.sh"

LOGDIR="${WORKER_LOGDIR:-$PROJECT_DIR/logs/ga_workers}"
mkdir -p "$LOGDIR"

for ((w = 1; w <= WORKERS; w++)); do
    python "$PROJECT_DIR/scripts/ga_worker.py" "$HOST" "$PORT" \
        > "$LOGDIR/$(hostname)_$w.log" 2>&1 &
done

# pbsdsh keeps the task alive only as long as this script runs, and killing the
# workers with it would strand the leader mid-trial.
wait
