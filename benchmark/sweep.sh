#!/usr/bin/env bash
# Usage: [SLURM=1] METHODS="ours vien" TARGETS="Pendulum-v1 ..." [SEEDS=20] [BUDGET=256] [N_INIT=8] benchmark/sweep.sh
# One job per (method, target, seed) through benchmark/run.py; complete runs are skipped and
# shorter or killed runs continue (a larger BUDGET extends them). Methods are named in benchmark/methods/__init__.py.
# With SLURM=1 each array task runs RUNS_PER_TASK jobs in a row (default: enough to keep the
# array at <= 1000 tasks; Unity takes at most 2000 queued jobs per user and 1900 per array).
set -euo pipefail

SEEDS=${SEEDS:-20}
BUDGET=${BUDGET:-256}
N_INIT=${N_INIT:-8}
JOBS=${JOBS:-10}
RESULTS_DIR=${RESULTS_DIR:-results/jcgs2027}
METHODS=${METHODS:?set METHODS, names from benchmark/methods/__init__.py}
TARGETS=${TARGETS:-"Pendulum-v1 Pendulum-v1-open-loop Swimmer-v5 Swimmer-v5-open-loop Ant-v5 Ant-v5-open-loop"}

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

# inside a slurm array task: run its RUNS_PER_TASK lines of the job list written at submission
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    export RUNNER=${RUNNER:-.venv/bin/python}
    first=$(( (SLURM_ARRAY_TASK_ID - 1) * ${RUNS_PER_TASK:?} + 1 ))
    sed -n "${first},$((first + RUNS_PER_TASK - 1))p" "${JOBS_FILE:?}" |
        while read -r method target seed; do job "$method" "$target" "$seed" < /dev/null; done
    exit
fi

jobs_file=$(mktemp "$RESULTS_DIR/jobs_$(date +%Y%m%d)_XXXXXX")
for method in $METHODS; do
    for target in $TARGETS; do
        for seed in $(seq 0 $((SEEDS - 1))); do
            echo "$method $target $seed"
        done
    done
done > "$jobs_file"

if [[ "${SLURM:-0}" == 1 ]]; then
    uv sync --inexact
    n=$(wc -l < "$jobs_file")
    RUNS_PER_TASK=${RUNS_PER_TASK:-$(( (n + 999) / 1000 ))}
    sbatch --export=ALL,JOBS_FILE="$jobs_file",RUNS_PER_TASK="$RUNS_PER_TASK" \
        --array="1-$(( (n + RUNS_PER_TASK - 1) / RUNS_PER_TASK ))" --partition="${PARTITION:-cpu}" --cpus-per-task=1 \
        --mem="${MEM:-8G}" --time="${TIME:-5-00:00:00}" --job-name=alga-eval ${SBATCH_ARGS:-} \
        --output="$RESULTS_DIR/logs/slurm_%A_%a.out" benchmark/sweep.sh
else
    tr '\n' '\0' < "$jobs_file" | xargs -0 -n 1 -P "$JOBS" bash -c 'job $1' _
fi
