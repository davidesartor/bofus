#!/usr/bin/env bash
# Every run of the JCGS 2027 paper (latex/jcgs2027/EXPERIMENTS.md), as four Slurm arrays.
# Usage: [BUDGET=64] [PILOT=1] [SLURM=0 JOBS=4] benchmark/jcgs2027.sh
#   BUDGET   evaluations per run (default 256). Runs resume and extend: launching again with a
#            larger BUDGET continues every saved run from where it stopped, killed runs from
#            their last checkpoint (benchmark/run.py), and complete runs are skipped.
#   PILOT=1  seed 0 only (119 runs): checks every method on every target and gives per-run times.
#            Let it finish before the full launch, which then extends or skips its runs.
# Other variables (PARTITION, TIME, MEM, SBATCH_ARGS, RESULTS_DIR) pass through to sweep.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export SLURM=${SLURM:-1}
seeds=20
[[ "${PILOT:-0}" == 1 ]] && seeds=1

MAIN="ours ours_fixed_l ours_l2 ours_uniform fixed_ard fixed_rkhs free_ard vien shilton kundu_rand ffbo cmaes random_prior random_uniform random_gp"
SUPPLEMENT="ours_init_uniform ours_raw_uniform ours_sigma0_0 ours_sigma0_0.5 ours_sigma0_2 ours_coverage_0.5 ours_coverage_2"

METHODS="$MAIN" SEEDS=$seeds benchmark/sweep.sh                                           # 1800 runs
METHODS="ours_no_zero" SEEDS=$seeds benchmark/sweep.sh                                    # 120
METHODS="ours_no_periodic" TARGETS="Pendulum-v1 Swimmer-v5" SEEDS=$seeds benchmark/sweep.sh  # 40
METHODS="$SUPPLEMENT" TARGETS="Pendulum-v1 Swimmer-v5 Swimmer-v5-open-loop" SEEDS=$seeds benchmark/sweep.sh  # 420
