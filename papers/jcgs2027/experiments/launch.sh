#!/usr/bin/env bash
# Every run of the JCGS 2027 paper (appendix "Experimental design and evaluation harness" of latex/main.tex), as Slurm arrays.
# Usage: [BUDGET=64] [SEEDS=3] [PILOT=1] [ABLATIONS=1] [SLURM=0 JOBS=4] experiments/launch.sh
#   BUDGET   evaluations per run (default 256). Runs resume and extend: launching again with a
#            larger BUDGET continues every saved run from where it stopped, killed runs from
#            their last checkpoint (benchmark/run.py), and complete runs are skipped.
#   PILOT=1  seed 0 only (128 main runs): checks every method on every target and gives per-run times.
#            Let it finish before the full launch, which then extends or skips its runs.
#   ABLATIONS=1  also the ablations and supplement; by default only ours, the baselines and random_prior.
# Other variables (PARTITION, TIME, MEM, SBATCH_ARGS, RESULTS_DIR) pass through to sweep.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export SLURM=${SLURM:-1}
seeds=${SEEDS:-20}
[[ "${PILOT:-0}" == 1 ]] && seeds=1

SYNTHETIC="gramacylee_ridge ackley_ridge hartmann_ridge rosenbrock_ridge michalewicz_ridge
  gramacylee_projection ackley_projection hartmann_projection rosenbrock_projection michalewicz_projection"
GYM="Pendulum-v1 Pendulum-v1-open-loop Swimmer-v5 Swimmer-v5-open-loop Ant-v5 Ant-v5-open-loop"
MAIN="ours botorch vien shilton kundu_rand ffbo cmaes random_prior"
ABLATIONS="ours_fixed_l ours_rkhs ours_uniform ours_no_prune fixed_rkhs free_ard random_uniform random_gp"
ATOMS="ours_m4 ours_m8 ours_m32"
KERNELS="ours_matern32 ours_rbf botorch_rbf"
SUPPLEMENT="ours_init_uniform ours_raw_uniform ours_coverage_0.5 ours_coverage_2"

METHODS="$MAIN" TARGETS="$GYM $SYNTHETIC" SEEDS=$seeds benchmark/sweep.sh  # 128 runs per seed
[[ "${ABLATIONS:-0}" == 1 ]] || exit 0
METHODS="$ABLATIONS" SEEDS=$seeds benchmark/sweep.sh                                      # 960
METHODS="$KERNELS" SEEDS=$seeds benchmark/sweep.sh                                        # 360
METHODS="ours_no_zero ours_no_around_best" SEEDS=$seeds benchmark/sweep.sh                # 240
METHODS="$ATOMS" TARGETS="$SYNTHETIC Pendulum-v1 Swimmer-v5" SEEDS=$seeds benchmark/sweep.sh  # 720
METHODS="ours_no_periodic" TARGETS="Pendulum-v1 Swimmer-v5" SEEDS=$seeds benchmark/sweep.sh  # 40
METHODS="$SUPPLEMENT" TARGETS="Pendulum-v1 Swimmer-v5 Swimmer-v5-open-loop" SEEDS=$seeds benchmark/sweep.sh  # 240
