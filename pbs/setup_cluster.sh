#!/bin/bash
# One-off setup of the V2 working copy on umbriel. Run from the project root
# on the workstation:
#
#     bash pbs/setup_cluster.sh
#
# Creates $REMOTE_DIR on the cluster as a real git working copy (so V2 results
# carry a commit hash -- the V1 runs did not, which is what repro-01 is about),
# then builds a python 3.11 venv with uv and installs the requirements.
#
# The old ~/finding_symmetries is left untouched. It is an rsync'd snapshot
# from February 2026 with no .git, still using the pre-rename `grass` naming.
#
# Path follows the umbriel convention of ~/projects/<project>/.

set -euo pipefail

REMOTE="${REMOTE:-umbriel}"
REMOTE_DIR="${REMOTE_DIR:-projects/finding-graph-symmetries}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"

LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> syncing $LOCAL_DIR -> $REMOTE:$REMOTE_DIR"

# .git is included on purpose so the working copy knows its own commit.
# Excluded: the V1 archive (large, not needed to run), the Overleaf tree
# (separate remote, gitignored), and any local venv.
#
# Also excluded: everything the cluster itself writes. This is --delete, so a
# remote-only directory is destroyed on the next sync -- which is exactly what
# happened on 2026-07-29, when re-running this script mid-experiment wiped the
# finished sa/qsa S' hyperparameter dirs (recovered from the Optuna journals via
# scripts/hyperopt_finalize.py). Anything produced on the cluster belongs on
# this list; pull it down with rsync in the other direction instead.
# --rsync-path creates the parent directory; rsync itself only creates the last
# path component, so ~/projects/ would otherwise have to exist already.
rsync -az --delete --info=stats1 \
    --rsync-path="mkdir -p ~/$REMOTE_DIR && rsync" \
    --exclude '.venv/' \
    --exclude 'venv/' \
    --exclude '/mlruns/' \
    --exclude '/archive/' \
    --exclude '/67851be11a3b6b283ba98815/' \
    --exclude '__pycache__/' \
    --exclude '.pytest_cache/' \
    --exclude '/runs/' \
    --exclude '/logs/' \
    --exclude '/solutions_calib/' \
    --exclude '/hyperparameters/*_sprime/' \
    "$LOCAL_DIR/" "$REMOTE:$REMOTE_DIR/"

echo "==> building venv"
ssh "$REMOTE" bash -lc "'
set -euo pipefail
mkdir -p \"\$HOME/$REMOTE_DIR\"
cd \"\$HOME/$REMOTE_DIR\"
export PATH=\"\$HOME/.local/bin:\$PATH\"
uv venv --allow-existing --python $PYTHON_VERSION .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -c \"import numpy, scipy, networkx, torch, optuna; print(\\\"deps ok:\\\", torch.__version__, optuna.__version__)\"
git rev-parse --short HEAD 2>/dev/null || echo \"(not a git repo)\"
'"

echo "==> done. Smoke test with:"
echo "    ssh $REMOTE 'cd \$HOME/$REMOTE_DIR && bash pbs/smoke_test.sh'"
