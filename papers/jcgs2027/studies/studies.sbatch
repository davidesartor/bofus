#!/bin/bash -l
# One of the small studies behind the figures (sampler, reach, cost or l2_limit). From papers/jcgs2027:
#   mkdir -p logs && sbatch --job-name=study-sampler studies/studies.sbatch sampler
# writes studies/data, which the scripts of figures/ draw.
#SBATCH --job-name=study
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --time=01:30:00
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
"$UV" run --no-sync python -u -m "studies.$1"
date
