#!/bin/bash -l
#SBATCH --job-name=bofus_prune_compare
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --array=0-39%20
#SBATCH --requeue
set -euo pipefail
hostname; date
export OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
args=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" docs/prune_compare/jobs.list)
echo "args: $args"
.venv/bin/python --version
# run.py resumes from its checkpoint after a preemption requeue
.venv/bin/python scripts/run.py $args --profile matern52 --m 8 --initial_acquisitions 4 \
    --budget 64 --results_dir papers/tbd/results/prune_compare --verbose
date
