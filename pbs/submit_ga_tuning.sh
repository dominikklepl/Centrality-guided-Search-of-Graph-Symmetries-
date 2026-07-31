#!/bin/bash
# Submit the GA and SGGA hyperparameter searches.
#
# One arm at a time: SGGA runs first, GA starts when it ends. Each is a
# multi-chunk allocation running a single sequential Optuna process whose trials
# are evaluated across all its chunks (see pbs/hyperopt_ga.pbs). They are two
# studies because the arms have separate parameters, not to parallelise a
# search.
#
# Sizing. A trial is 60 training graphs and a graph holds 10 cores, so a chunk
# does 3 at a time: 20 waves and about 9 hours on one chunk, 4 waves and under 2
# on six. Six chunks is half the qlong cap, which is why the arms are serialised
# rather than run together -- two of these at once would leave nothing for
# anything else, ours or anyone's.
#
# The dependency is `afterany`, not `afterok`: a job that hits walltime exits
# non-zero, and that is the expected way for a search of this length to end.
# `afterok` would silently never start the second arm.
#
# Trials. Fewer than the 500 the cheap methods got, and for a reason that is
# about cost per trial rather than about rigour: a BASIN trial is seconds, a GA
# trial is hours. What matters for TPE is trials per dimension, and the space
# here is deliberately small -- six dimensions for GA, nine for SGGA (see
# scripts/hyperopt_ga.py) -- so 100 trials is 11-17 per dimension, in the range
# where the sampler beats random search. Pruning does the rest: with four
# stratified batches a hopeless configuration is dropped after 15 graphs.
#
# Usage:
#   bash pbs/submit_ga_tuning.sh [chunks_per_arm] [trials]
#
# A job that hits walltime simply stops. Every completed trial is in the
# journal, so resubmitting the same command resumes the study.

set -euo pipefail

CHUNKS="${1:-6}"
TRIALS="${2:-100}"
METRIC="${METRIC:-sprime}"
WEIGHTING="${WEIGHTING:-pairs}"
BATCHES="${BATCHES:-4}"

cd "$(dirname "$0")/.."

FIRST=$(qsub -N "hyp_sgga" \
    -l "select=${CHUNKS}:ncpus=32:mem=120gb" \
    -v "SYM_GA_VARIANT=sgga,METRIC=${METRIC},WEIGHTING=${WEIGHTING},TRIALS=${TRIALS},BATCHES=${BATCHES}" \
    pbs/hyperopt_ga.pbs)
echo "sgga: $FIRST"

SECOND=$(qsub -N "hyp_ga" \
    -W "depend=afterany:${FIRST}" \
    -l "select=${CHUNKS}:ncpus=32:mem=120gb" \
    -v "SYM_GA_VARIANT=ga,METRIC=${METRIC},WEIGHTING=${WEIGHTING},TRIALS=${TRIALS},BATCHES=${BATCHES}" \
    pbs/hyperopt_ga.pbs)
echo "ga  : $SECOND (starts after $FIRST)"

echo "${CHUNKS} chunks per arm, $TRIALS trials, $BATCHES batches, one arm at a time"
