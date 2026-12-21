#!/usr/bin/env bash
# Usage: [SLURM=1] METHODS="ours vien" TARGETS="Pendulum-v1 ..." [SEEDS=20] [BUDGET=256] [N_INIT=8] benchmark/sweep.sh
# One job per (method, target, seed) through benchmark/run.py; complete runs are skipped and
# shorter or killed runs continue (a larger BUDGET extends them). Methods are named in benchmark/methods/__init__.py.
# With SLURM=1 a login-node watcher (benchmark/watch.sh, 24 h at a time) submits the runs as TIME-long array tasks (default
# 4 h) and resubmits each interrupted run, which resumes from its checkpoint, until all are complete.
set -euo pipefail

SEEDS=${SEEDS:-20}
BUDGET=${BUDGET:-256}
N_INIT=${N_INIT:-8}
JOBS=${JOBS:-10}
RESULTS_DIR=${RESULTS_DIR:-results}
METHODS=${METHODS:?set METHODS, names from benchmark/methods/__init__.py}
TARGETS=${TARGETS:-"Pendulum-v1 Pendulum-v1-open-loop Swimmer-v5 Swimmer-v5-open-loop Ant-v5 Ant-v5-open-loop"}

# one process per core, each pinned to a single thread
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export BUDGET N_INIT RESULTS_DIR

job() {
    local method=$1 target=$2 seed=$3
    local log="$RESULTS_DIR/logs/${target}_${method}_${seed}.log"
    ${RUNNER:-uv run python} -m benchmark.run --method "$method" --target "$target" --seed "$seed" \
        --budget "$BUDGET" --n_init "$N_INIT" --results_dir "$RESULTS_DIR" >> "$log" 2>&1 \
        && echo "done: $method $target $seed" || echo "FAILED: $method $target $seed"
}
export -f job

mkdir -p "$RESULTS_DIR/logs"

# inside a slurm array task: run its RUNS_PER_TASK lines of the job list written at submission
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    export RUNNER=${RUNNER:-../../.venv/bin/python}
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
    mkdir -p "$RESULTS_DIR/logs"
    log="$RESULTS_DIR/logs/watch_$(basename "$jobs_file").out"
    setsid nohup benchmark/watch.sh "$jobs_file" > "$log" 2>&1 < /dev/null &
    echo "watcher pid $! on $(hostname), log $log"
else
    tr '\n' '\0' < "$jobs_file" | xargs -0 -n 1 -P "$JOBS" bash -c 'job $1' _
fi
