#!/bin/bash -l
# Numerical check of the L2 limit (supplement S1). Submit from papers/jcgs2027:
#   mkdir -p logs && sbatch experiments/l2_limit.sbatch
# then copy results/l2_limit/l2_limit.pdf to latex/figures/ and update the numbers of S1.
#SBATCH --job-name=l2-limit
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
set -euo pipefail
hostname
date
module list
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
UV="$HOME/.local/bin/uv"
"$UV" run --no-sync python -c "import sys; print(sys.executable, sys.version)"
"$UV" run --no-sync python -u -m experiments.l2_limit --out results/l2_limit
