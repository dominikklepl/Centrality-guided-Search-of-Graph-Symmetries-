#!/usr/bin/env bash
# Submit the two taboo-search arms over the real structural connectomes
# (task card compute-02, reviewers R2.4 / R3 / R4.1).
#
# 88 subjects x 8 graph sets (5/10/15/40% thresholded, OMSTk2/4/7/15) = 704
# graphs per arm, at the same 5 recorded restarts and the same 120000-iteration
# budget as the synthetic test set, so the real and synthetic tables are read on
# the same axis.
#
# Both arms in one tree, `solutions_real_v2/`:
#   * not `solutions_real/`   -- that holds the 5-restart SA/QSA/BASIN/random runs
#     made before the V2 method redesign, under the `_sprime` suffixed parameter
#     sets that predate the adopted unsuffixed ones. Mixing a post-redesign arm
#     into it would produce a table whose rows were tuned against different
#     corpora.
#   * not `solutions_real_r20/` -- that is the 20-restart sweep.
#
# SUFFIX is deliberately left empty, i.e. `hyperparameters/{method}_hyperopt/`,
# the adopted V2 set. Note that pbs/submit_real_r20.sh still passes
# `SUFFIX=_sprime`, which was correct when the suffixed searches were the
# candidate set and is stale now; do not copy it here.
#
# Cost: the synthetic test set ran TS at ~72 s and SGTS-A at ~96 s per graph for
# all 5 restarts at n=100, so 792 graphs at n=90 is well under an hour of
# wall-clock per arm on 32 cores. Walltime is set generously anyway because a
# kill costs a resubmission and the runners resume.
#
# 2026-08-06: the data-driven OMST set and OMSTk1 are dropped (the GCE optimum is
# k=1, a bare spanning tree, for 12 of 88 subjects, and k=2 for the other 76 --
# so both sets measure tree artefacts), the proportional thresholds are now
# MST-seeded so no subject is disconnected, and 10% is added. Only the 5% set
# changed content (19 subjects, 1-3 edges each); 15/40/OMSTk2/4/7/15 are
# byte-identical, so their solutions stand and the runners will skip them.
#
# Run ON umbriel, after rsyncing the repo:
#   bash pbs/submit_real_ts.sh          # dry run
#   bash pbs/submit_real_ts.sh --go     # submit both arms

set -euo pipefail
cd "$(dirname "$0")/.."

METHODS=(run_tabu.py run_tabu_hybrid.py)

GO=0
ONLY=""
for arg in "$@"; do
    case "$arg" in
        --go) GO=1 ;;
        *)    ONLY="$arg" ;;
    esac
done

n=0
for m in "${METHODS[@]}"; do
    if [[ -n "$ONLY" && "$m" != *"$ONLY"* ]]; then
        continue
    fi
    n=$((n + 1))
    cmd=(qsub -q qprodu -l walltime=08:00:00
         -v "RUNNER=$m,OUTDIR=solutions_real_v2,RESTARTS=5" pbs/run_real_sc.pbs)
    if [[ "$GO" -eq 1 ]]; then
        "${cmd[@]}"
    else
        echo "${cmd[*]}"
    fi
done

if [[ "$GO" -eq 1 ]]; then
    echo "submitted $n job(s) -> solutions_real_v2/"
    echo "watch with: qstat -u \$USER"
else
    echo
    echo "$n job(s) (dry run). Re-run with --go to submit."
fi
