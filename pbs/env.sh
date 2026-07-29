#!/bin/bash
# Common environment for every PBS job in this directory. Sourced, not run.
#
# umbriel notes (checked 2026-07-29):
#   * 16 compute nodes; node01-node14 carry qprodu/qlong, node15-16 are qmatlab only
#   * 32 PBS-schedulable ncpus per node, ~395 GB RAM
#   * the OS exposes 64 logical cores and PBS does not use cpusets, so
#     cpu_count() reports 64 regardless of what was requested. $NCPUS is the
#     only truthful signal of the allocation -- everything below derives from it
#   * no GPUs, so torch runs on CPU
#   * the per-user cap is 12 *chunks* server-wide (qlong separately capped at
#     10), not cores. Fatter jobs are therefore free throughput
#   * local filesystem, no scratch dance
#   * never submit to qall

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/projects/finding-graph-symmetries}"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv}"

cd "$PROJECT_DIR"

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# Truthful core count: NCPUS inside a job, else fall back for interactive use.
CORES="${NCPUS:-}"
if ! [[ "$CORES" =~ ^[0-9]+$ ]] || [[ "$CORES" -lt 1 ]]; then
    CORES=2
    echo "NCPUS unset (interactive?), assuming $CORES cores"
fi
export CORES

# We run one worker process per allocated core, so every worker must stay
# single-threaded. Without this each numpy/torch worker would start 64 BLAS
# threads and the node would be oversubscribed many times over.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# No GPU on this cluster.
export BASIN_USE_GPU=0

export MPLCONFIGDIR="$PROJECT_DIR/.cache/matplotlib"
mkdir -p "$PROJECT_DIR/logs" "$PROJECT_DIR/runs/optuna" "$PROJECT_DIR/.cache"

echo "host       : $(hostname)"
echo "job        : ${PBS_JOBID:-interactive}"
echo "project    : $PROJECT_DIR"
echo "python     : $(python --version 2>&1) at $(command -v python)"
echo "cores      : $CORES (NCPUS=${NCPUS:-unset}, cpu_count reports $(nproc))"
echo "commit     : $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "started    : $(date -Is)"
