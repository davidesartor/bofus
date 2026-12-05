#!/usr/bin/env bash
# Usage: [SLURM=1] CONFIGS="ours vien" TARGETS="ackley_ridge ..." [SEEDS=20] [BUDGET=256] [N_INIT=8] scripts/sweep_eval.sh
# One job per (config, target, seed) through scripts/evaluate.py; complete runs are skipped,
# so the sweep can be relaunched. Configs are named in src/evaluation/configs.py.
set -euo pipefail

SEEDS=${SEEDS:-20}
BUDGET=${BUDGET:-256}
N_INIT=${N_INIT:-8}
JOBS=${JOBS:-10}
RESULTS_DIR=${RESULTS_DIR:-results/jcgs2027}
CONFIGS=${CONFIGS:?set CONFIGS, names from src/evaluation/configs.py}
TARGETS=${TARGETS:-"gramacylee_ridge ackley_ridge hartmann_ridge rosenbrock_ridge michalewicz_ridge gramacylee_projection ackley_projection hartmann_projection rosenbrock_projection michalewicz_projection"}

# one process per core, each pinned to a single thread
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export BUDGET N_INIT RESULTS_DIR

job() {
    local config=$1 target=$2 seed=$3
    local log="$RESULTS_DIR/logs/${target}_${config}_${seed}.log"
    ${RUNNER:-uv run} scripts/evaluate.py --config "$config" --target "$target" --seed "$seed" \
        --budget "$BUDGET" --n_init "$N_INIT" --results_dir "$RESULTS_DIR" > "$log" 2>&1 \
        && echo "done: $config $target $seed" || echo "FAILED: $config $target $seed"
}
export -f job

mkdir -p "$RESULTS_DIR/logs"

# inside a slurm array task: run its line of the job list written at submission
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    export RUNNER=${RUNNER:-.venv/bin/python}
    job $(sed -n "${SLURM_ARRAY_TASK_ID}p" "${JOBS_FILE:?}")
    exit
fi

jobs_file="$RESULTS_DIR/jobs_$(date +%s).txt"
for config in $CONFIGS; do
    for target in $TARGETS; do
        for seed in $(seq 0 $((SEEDS - 1))); do
            echo "$config $target $seed"
        done
    done
done > "$jobs_file"

if [[ "${SLURM:-0}" == 1 ]]; then
    uv sync --inexact
    sbatch --export=ALL,JOBS_FILE="$jobs_file" \
        --array="1-$(wc -l < "$jobs_file")" --partition="${PARTITION:-cpu}" --cpus-per-task=1 \
        --mem="${MEM:-8G}" --time="${TIME:-2-00:00:00}" --job-name=bofus-eval \
        --output="$RESULTS_DIR/logs/slurm_%A_%a.out" scripts/sweep_eval.sh
else
    tr '\n' '\0' < "$jobs_file" | xargs -0 -n 1 -P "$JOBS" bash -c 'job $1' _
fi
