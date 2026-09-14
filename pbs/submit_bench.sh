#!/usr/bin/env bash
# Submit every reported method over the four public benchmark networks.
#
# Why these graphs get their own submit script rather than a row in the SC one:
#
#   * ONE FIXED-POINT ARM, AND IT IS THE UNCAPPED ONE. Their exact automorphisms
#     are near-identity -- a single jazz twin swap has F/n = 0.990, all seven at
#     once 0.929 -- so both SC arms (F <= 0.25n and F = 0) structurally forbid
#     every automorphism these networks have, and the ground-truth question is
#     unanswerable in either. Every job therefore carries FPFRAC=1.0, i.e.
#     fp = n-2, V1's setting, which excludes the identity and nothing else.
#     FPFRAC rather than --max-fixed-points because only the TS family has that
#     flag: SA, the GA, BASIN's memetic arm and restart_key all read
#     COLLAPSE_FRACTION instead, so the flag would have put the methods in
#     *different* arms and the comparison would have been between plumbing.
#   * ONE GRAPH PER NETWORK, so the distribution comes from RESTARTS (20), not
#     from graphs. There is nothing to shard over; sizing is per method.
#   * n VARIES PER NETWORK, from 161 to 4941, so the fp bound and the method list
#     are both per network.
#
# The graphs and their exact automorphism groups come from
# scripts/prepare_benchmark_graphs.py; scripts/benchmark_ground_truth.py scores
# the resulting tree against the groups.
#
# Method list. QSA and BASIN are ABSENT ON THE POWER GRID, not omitted silently:
# both project onto the doubly-stochastic set through the Hungarian algorithm,
# which is O(n^3) per iteration, i.e. ~1.2e11 operations per iteration at
# n=4941. State that in the paper. Everything else runs everywhere, subject to
# the measured per-restart cost below.
#
# Run ON umbriel, after rsyncing data/real/graphs/BENCH/ and the scripts:
#   bash pbs/submit_bench.sh                 # dry run, prints every qsub
#   bash pbs/submit_bench.sh --go
#   bash pbs/submit_bench.sh --go JAZZ PDZ   # only these networks
#   bash pbs/submit_bench.sh --go --methods "run_tabu.py run_qsa.py"
#   bash pbs/submit_bench.sh --force-untuned   # include methods with no tuned pickle
#
# A method whose adopted best_params.pkl does not exist yet is SKIPPED and counted,
# because run_basin.py falls back to its defaults with only a warning. POWER additionally
# runs at a reduced uniform iteration budget; both are explained where they are set.

set -euo pipefail
cd "$(dirname "$0")/.."

OUTDIR=solutions_bench
TESTDIR=data/real/graphs/BENCH
RESTARTS=20

# n per network, for reference only -- FPFRAC is a fraction, so nothing here has
# to be kept in sync: JAZZ 198, PDZ 161, NETSCIENCE 379, POWER 4941. The
# authoritative record is data/real/graphs/BENCH/manifest.json.

ALL_METHODS=(
    run_random.py
    run_annealing.py run_annealing_centrality.py run_annealing_hybrid.py
    run_genetic.py run_genetic_centrality.py
    run_pso.py run_pso_centrality.py
    run_de.py run_de_centrality.py
    run_tabu.py run_tabu_centrality.py run_tabu_hybrid.py
    run_qsa.py run_qsa_centrality.py
    run_basin.py run_basin_centrality.py
)
# Dropped on the power grid for cost, with the reason in the paper. SGBASIN joins
# BASIN and both QSA arms: the guided arm changes the move bias, not the Hungarian
# projection that makes the family O(n^3) per iteration at n=4941.
POWER_EXCLUDE=(run_qsa.py run_qsa_centrality.py run_basin.py run_basin_centrality.py)

# Also dropped on POWER, for a different reason: these four expose no budget flag,
# so they would run at their tuned 30000 iterations. At the measured ~2.1 s per
# actual iteration and run_tabu's four internal runs per recorded restart that is
# ~70 h for *one* of the 20 restarts, i.e. a certain walltime kill with no partial
# resume -- the cell would simply be missing.
#
# Cutting the guided arms costs nothing here, and the test set says so: POWER is the
# BA/ER regime (no planted mirror, near-identity exact automorphisms), where guidance
# and the bandit are measurably *worse* than plain TS -- SGTS-A vs TS is Delta median
# +0.0014 on BA+ER and +0.0015 on LRM, both p < 1e-4 over 1200/1600 paired graphs
# (results/combined_results_v2.csv). Guidance pays only where an orbit is
# planted (MMM: SGTS-A 0.0130 vs TS 0.0293), which POWER is not. The three small
# networks keep all arms, so the guided/unguided ablation is still reported on
# benchmark data -- just not at n=4941.
POWER_EXCLUDE_BUDGET=(run_tabu_centrality.py run_tabu_hybrid.py run_genetic.py run_genetic_centrality.py)

# POWER's own iteration budget, and the flag each method spells it with. Measured
: plain TS on n=4941 costs a stable 1.12 s/iteration after an 88 s
# setup, and `run_tabu` runs four internal runs per recorded restart, so the tuned
# 30000 iterations would be ~70 h per restart -- no margin inside a 72 h qlong job.
# 8000 iterations is ~19 h per restart, and every method on POWER gets the same
# reduced budget, so the within-network comparison stays equal-budget. The three
# small networks keep their tuned budgets, so this array is consulted for POWER only.
POWER_ITERS=8000
declare -A ITER_FLAG=(
    [run_random.py]=--n-iter
    [run_annealing.py]=--steps [run_annealing_centrality.py]=--steps
    [run_annealing_hybrid.py]=--steps
    [run_pso.py]=--max-iter [run_pso_centrality.py]=--max-iter
    [run_de.py]=--max-iter  [run_de_centrality.py]=--max-iter
    [run_tabu.py]=--iterations
    [run_qsa.py]=--steps [run_qsa_centrality.py]=--steps [run_basin.py]=--steps
    [run_basin_centrality.py]=--steps
)
# The hybrid arms are delegating runners -- run_annealing_hybrid
# re-enters run_annealing_centrality and run_basin_centrality re-enters run_basin,
# each after setting one env switch -- so they take the parent's flags, and --steps
# is the parent's budget flag in both cases.
# The methods with no budget flag are POWER_EXCLUDE_BUDGET above, so nothing reaches
# POWER without an explicit budget. Any future runner missing from ITER_FLAG *and*
# from both exclusion lists is caught below rather than silently submitted at its
# tuned budget.

GO=0
FORCE_UNTUNED=0
NETWORKS=()
METHODS=("${ALL_METHODS[@]}")
while [[ $# -gt 0 ]]; do
    case "$1" in
        --go) GO=1 ;;
        --force-untuned) FORCE_UNTUNED=1 ;;
        --methods) shift; read -r -a METHODS <<< "$1" ;;
        JAZZ|PDZ|NETSCIENCE|POWER) NETWORKS+=("$1") ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done
if [[ ${#NETWORKS[@]} -eq 0 ]]; then
    NETWORKS=(JAZZ PDZ NETSCIENCE POWER)
fi

submit() {
    if [[ "$GO" -eq 1 ]]; then
        "$@"
    else
        echo "$*"
    fi
}

# Refuse a method whose adopted pickle does not exist yet. run_basin.py warns and falls
# back to its defaults rather than failing, so without this gate a submission made while
# a search is still running would quietly produce untuned numbers.
# --force-untuned overrides it, for a deliberate defaults-only probe.
#
# The key is the hyperparameter directory stem, which is NOT the runner's name:
# run_annealing.py loads sa_hyperopt, run_basin.py loads basin_hyperopt. Spelled out
# rather than parsed out of the source, because the runners set it three different ways
# (a literal, an ALGORITHM constant, and a dict indexed by an env var).
declare -A PARAM_KEY=(
    [run_annealing.py]=sa           [run_annealing_centrality.py]=sa_centrality
    [run_annealing_hybrid.py]=sa_hybrid
    [run_pso.py]=pso                [run_pso_centrality.py]=pso_centrality
    [run_de.py]=de                  [run_de_centrality.py]=de_centrality
    [run_tabu.py]=tabu              [run_tabu_centrality.py]=tabu_centrality
    [run_tabu_hybrid.py]=tabu_hybrid
    [run_qsa.py]=qsa                [run_qsa_centrality.py]=qsa_centrality
    [run_basin.py]=basin            [run_basin_centrality.py]=basin_centrality
    [run_genetic.py]=ga             [run_genetic_centrality.py]=ga_cg
)
# Only run_random.py loads no pickle -- the random baseline has nothing to tune -- so it is
# always ready. The GA arms do load one: they go through
# src/utils/ga_params.py, which puts the tuned values in the environment before the GA is
# imported (params.py and fitness.py read SYM_GA_* once, at import). They warn and fall back
# to the shipped defaults on a missing pickle rather than failing, which is exactly the
# silent-untuned case ready() exists to catch, so they are gated like the rest.
ready() {
    local key="${PARAM_KEY[$1]:-}"
    [[ -z "$key" ]] && return 0
    [[ -f "hyperparameters/${key}_hyperopt/best_params.pkl" ]]
}

n=0
skipped=0
for network in "${NETWORKS[@]}"; do
    # The power grid is 13x the largest tuned size, so it gets the long queue and
    # a full walltime; the three small networks are minutes per restart -- except
    # the QSA arms, whose tuned max_iter is 100000. Pooling their restarts brought
    # NETSCIENCE from 159 h of cpu-time to ~8 h of wall-clock, which is exactly the
    # old 08:00:00 ceiling: 47083/47084 were killed at 08:01 with 7 of 20 restarts
    # printed and nothing written, because the runner saves once at the end. 24 h
    # is the same margin the other methods already had.
    if [[ "$network" == "POWER" ]]; then
        queue=qlong
        walltime=72:00:00
    else
        queue=qprodu
        walltime=24:00:00
    fi
    for method in "${METHODS[@]}"; do
        if [[ "$network" == "POWER" ]] && [[ " ${POWER_EXCLUDE[*]} " == *" $method "* ]]; then
            echo "skip $method on POWER: O(n^3) Hungarian projection at n=4941" >&2
            continue
        fi
        if [[ "$network" == "POWER" ]] && [[ " ${POWER_EXCLUDE_BUDGET[*]} " == *" $method "* ]]; then
            echo "skip $method on POWER: no budget flag, would run at its tuned 30000" \
                 "iterations (~70 h per restart) -- and guidance loses in this regime" >&2
            continue
        fi
        if [[ "$FORCE_UNTUNED" -eq 0 ]] && ! ready "$method"; then
            echo "skip $method: hyperparameters/${PARAM_KEY[$method]}_hyperopt/best_params.pkl" \
                 "does not exist yet (search still running); --force-untuned to override" >&2
            skipped=$((skipped + 1))
            continue
        fi
        # The BASIN family is the only one whose pool is opt-in (`--parallel`); every other
        # runner takes `--no-parallel` to turn it off. Submitted without it, BASIN runs on 1
        # of the 32 cores it asked for -- the same job went from a projected ~59 h to
        # 02:05:44 once the flag was added. run_basin_centrality.py delegates into run_basin.main(), so it
        # inherits the same opt-in and must be matched here too.
        extra=""
        if [[ "$method" == "run_basin.py" || "$method" == "run_basin_centrality.py" ]]; then
            extra="--parallel"
        fi
        # The QSA arms spread one graph's restarts over the allocation. Every runner's
        # own pool is over *graphs*, and a benchmark network is one graph, so QSA ran
        # its 20 restarts serially -- 28,603 s each on NETSCIENCE, i.e. 159 h, which is
        # why QSA/JAZZ, QSA/NETSCIENCE and SGQSA/NETSCIENCE were walltime kills rather
        # than results. Restart `r` is seeded `seed + r * inner_runs + inner`, a pure
        # function of r, so pooling is bit-identical to the sequential loop.
        # OMP_NUM_THREADS=1 comes from pbs/env.sh, so the workers do not
        # oversubscribe through BLAS.
        if [[ "$method" == "run_qsa.py" || "$method" == "run_qsa_centrality.py" ]]; then
            extra="${extra:+$extra }--restart-workers $RESTARTS"
        fi
        # POWER only: the reduced uniform budget. Every method that survives the two
        # exclusion lists has a flag for it; a missing entry is a bug, not a default.
        if [[ "$network" == "POWER" ]]; then
            if [[ -z "${ITER_FLAG[$method]:-}" ]]; then
                echo "refusing $method on POWER: no entry in ITER_FLAG and not excluded" \
                     "-- add its budget flag or exclude it explicitly" >&2
                exit 3
            fi
            extra="${extra:+$extra }${ITER_FLAG[$method]} $POWER_ITERS"  # quoted into -v below
        fi
        submit qsub -q "$queue" -l "walltime=$walltime" \
            -v "RUNNER=$method,GRAPHTYPE=$network,TESTDIR=$TESTDIR,OUTDIR=$OUTDIR,RESTARTS=$RESTARTS,FPFRAC=1.0${extra:+,EXTRA=\"$extra\"}" \
            pbs/run_real_sc.pbs
        n=$((n + 1))
    done
done

if [[ "$GO" -eq 1 ]]; then
    echo "submitted $n job(s), skipped $skipped untuned -> $OUTDIR"
    echo "score with: python scripts/benchmark_ground_truth.py --solutions-dir $OUTDIR --prefix bench"
else
    echo
    echo "$n job(s) (dry run), $skipped skipped as untuned."
    echo "Re-run with --go to submit."
fi
