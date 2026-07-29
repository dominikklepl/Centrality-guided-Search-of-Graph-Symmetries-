#!/bin/bash
# Cheap end-to-end check of the hyperopt plumbing before anything is queued:
# one trial per worker per method against a shared journal, on the login node,
# so it finishes in minutes rather than hours.
#
#     PROJECT_DIR=$HOME/finding_symmetries_v2 bash pbs/smoke_test.sh

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

SMOKE="$PROJECT_DIR/runs/optuna/smoke"
rm -rf "$SMOKE"
mkdir -p "$SMOKE"

# A one-graph-type training set, so a trial costs minutes instead of hours.
# The real searches use all of data/training/.
MINI="$SMOKE/data"
mkdir -p "$MINI/BA"
ln -s "$PROJECT_DIR"/data/training/BA/*nNodes20*.p "$MINI/BA/" 2>/dev/null || true
MINI_REL="runs/optuna/smoke/data"
echo "mini training set: $(ls "$MINI"/BA | wc -l) file(s)"

for METHOD in sa sa_centrality qsa basin; do
    for METRIC in s sprime; do
        echo "=== $METHOD / $METRIC ==="
        # Two workers on one journal, to exercise the shared-storage path.
        for i in 1 2; do
            OPTUNA_WORKER_ID="$i" \
            python "scripts/hyperopt_${METHOD}.py" \
                --metric "$METRIC" \
                --trials 1 \
                --storage "$SMOKE/${METHOD}_${METRIC}.journal" \
                --out-dir "$SMOKE/out_${METHOD}_${METRIC}" \
                --data-dir "$MINI_REL" &
        done
        wait
        python scripts/hyperopt_finalize.py "$METHOD" \
            --metric "$METRIC" \
            --storage "$SMOKE/${METHOD}_${METRIC}.journal" \
            --out-dir "$SMOKE/out_${METHOD}_${METRIC}"
    done
done

echo
echo "All eight combinations completed. Results under $SMOKE (safe to delete)."
echo "Nothing under hyperparameters/ was touched."
