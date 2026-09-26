#!/bin/bash
# Start this chunk's share of the GA graph workers and hold the chunk until the
# leader dismisses them. Launched once per chunk by pbsdsh from
# pbs/hyperopt_ga.pbs; not meant to be run by hand.
#
# Usage: ga_worker_launch.sh <project-dir> <leader-host> <port> <workers> [script]
#
# [script] is the worker program, relative to the project directory; it
# defaults to scripts/ga_worker.py. pbs/hyperopt_qsa_dist.pbs passes
# scripts/qsa_worker.py, which holds one core per worker instead of ten.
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
WORKER_SCRIPT="${5:-scripts/ga_worker.py}"

export PROJECT_DIR
# NCPUS is not exported into a pbsdsh task; env.sh only uses it to size pools we
# are not creating here, and the worker count came in as an argument anyway.
source "$PROJECT_DIR/pbs/env.sh"

LOGDIR="${WORKER_LOGDIR:-$PROJECT_DIR/logs/ga_workers}"
mkdir -p "$LOGDIR"

# Take the workers down with this script, whatever kills it. qdel signals the
# job's session, and a pbsdsh task that dies while its children are still
# running leaves them reparented to init: full-CPU python processes on a node
# PBS now reports as free. That is the failure the admin sees, and it has
# happened on this cluster before (probe_scalability.py, 33 orphans across five
# nodes). The workers are plain children here -- no setsid -- so a
# kill on the list is enough; killing the group would be wrong, since with no
# new session the group includes pbsdsh itself.
WORKER_PIDS=()

_reap_workers() {
    local sig="${1:-}"
    trap - TERM INT HUP EXIT
    [[ ${#WORKER_PIDS[@]} -gt 0 ]] || return 0
    kill -TERM "${WORKER_PIDS[@]}" 2>/dev/null || true
    # Give a worker mid-generation a moment to close its log, then insist. The
    # check has to be per-pid: `kill -0 a b c` fails as soon as *one* of them is
    # gone, which would let the rest survive.
    local alive pid
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        alive=0
        for pid in "${WORKER_PIDS[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then alive=1; fi
        done
        if [[ "$alive" -eq 0 ]]; then break; fi   # `x && break` would trip set -e
        sleep 1
    done
    kill -KILL "${WORKER_PIDS[@]}" 2>/dev/null || true
    if [[ -n "$sig" ]]; then                 # keep the exit status honest
        trap - "$sig"
        kill -"$sig" $$
    fi
}

trap '_reap_workers TERM' TERM
trap '_reap_workers INT' INT
trap '_reap_workers HUP' HUP
trap '_reap_workers' EXIT

for ((w = 1; w <= WORKERS; w++)); do
    python "$PROJECT_DIR/$WORKER_SCRIPT" "$HOST" "$PORT" \
        > "$LOGDIR/$(hostname)_$w.log" 2>&1 &
    WORKER_PIDS+=("$!")
done

# pbsdsh keeps the task alive only as long as this script runs, and killing the
# workers with it would strand the leader mid-trial. `wait` is interruptible, so
# the traps above still fire while it is blocked here.
wait
