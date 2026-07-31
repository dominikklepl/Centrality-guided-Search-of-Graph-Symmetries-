#!/bin/bash
# Submit the GA/SGGA guided-fitness sensitivity sweep: 14 jobs.
#
#   12x  SGGA, one job per (block b1/b2/b3, weight 10/1/0.1/0)
#    1x  SGGA, block b4 (LRM n=100 rew0) with all four weights -- the cheapest
#        block, so it does not deserve four slots of its own
#    1x  unguided GA over every block, as the reference line. GA's fitness has
#        no centrality term at all, so it is invariant to the weight and is run
#        once rather than four times. It is rerun here rather than read off the
#        V1 results so that it shares the sweep's restart count and seeds.
#
# 14 jobs against a 12-chunk server-wide cap: the surplus queues and starts as
# slots free. Rerun this script to resume anything killed at walltime -- the
# sweep script skips restarts already on disk.

set -euo pipefail
cd "$(dirname "$0")/.."

for block in b1 b2 b3; do
    for weight in 10 1 0.1 0; do
        name="gasens_${block}_w${weight//./p}"
        qsub -N "$name" -v "BLOCKS=$block,WEIGHTS=$weight" pbs/ga_sensitivity.pbs
    done
done

qsub -N gasens_b4 -v 'BLOCKS=b4,WEIGHTS=10 1 0.1 0' pbs/ga_sensitivity.pbs
qsub -N gasens_ga -v 'BLOCKS=b1 b2 b3 b4,WEIGHTS=10,VARIANT=ga' pbs/ga_sensitivity.pbs
