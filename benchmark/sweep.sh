#!/usr/bin/env bash
# Usage: [SLURM=1] METHODS="ours vien" TARGETS="ackley_ridge ..." [SEEDS=20] [BUDGET=256] [N_INIT=8] benchmark/sweep.sh
# One job per (method, target, seed) through benchmark/run.py; complete runs are skipped,
# so the sweep can be relaunched. Methods are named in benchmark/methods/__init__.py.
set -euo pipefail

SEEDS=${SEEDS:-20}
BUDGET=${BUDGET:-256}
N_INIT=${N_INIT:-8}
JOBS=${JOBS:-10}
RESULTS_DIR=${RESULTS_DIR:-results/jcgs2027}
METHODS=${METHODS:?set METHODS, names from benchmark/methods/__init__.py}
TARGETS=${TARGETS:-"gramacylee_ridge ackley_ridge hartmann_ridge rosenbrock_ridge michalewicz_ridge gramacylee_projection ackley_projection hartmann_projection rosenbrock_projection michalewicz_projection"}

# one process per core, each pinned to a single thread
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export BUDGET N_INIT RESULTS_DIR

job() {
    local method=$1 target=$2 seed=$3
    local log="$RESULTS_DIR/logs/${target}_${method}_${seed}.log"
    ${RUNNER:-uv run python} -m benchmark.run --method "$method" --target "$target" --seed "$seed" \
        --budget "$BUDGET" --n_init "$N_INIT" --results_dir "$RESULTS_DIR" > "$log" 2>&1 \
        && echo "done: $method $target $seed" || echo "FAILED: $method $target $seed"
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
for method in $METHODS; do
    for target in $TARGETS; do
        for seed in $(seq 0 $((SEEDS - 1))); do
            echo "$method $target $seed"
        done
    done
done > "$jobs_file"

if [[ "${SLURM:-0}" == 1 ]]; then
    uv sync --inexact
    sbatch --export=ALL,JOBS_FILE="$jobs_file" \
        --array="1-$(wc -l < "$jobs_file")" --partition="${PARTITION:-cpu}" --cpus-per-task=1 \
        --mem="${MEM:-8G}" --time="${TIME:-2-00:00:00}" --job-name=bofus-eval \
        --output="$RESULTS_DIR/logs/slurm_%A_%a.out" benchmark/sweep.sh
else
    tr '\n' '\0' < "$jobs_file" | xargs -0 -n 1 -P "$JOBS" bash -c 'job $1' _
fi
