#!/bin/bash
# Usage: benchmark/watch.sh RUNS_FILE   (runs on the login node; benchmark/sweep.sh starts it with SLURM=1)
# Keeps a sweep going in short chunks: every INTERVAL seconds, each run of RUNS_FILE ("method target seed"
# lines) that is neither complete, failed nor held by a queued task is submitted as a TIME array task
# (benchmark/sweep.sh); runs resume from their checkpoint (benchmark/run.py). Exits once nothing is left, or
# after MAX_EMPTY arrays in a row that ended without saving anything.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
RUNS_FILE=${1:?runs file}
RESULTS_DIR=${RESULTS_DIR:-results}
BUDGET=${BUDGET:-256}
N_INIT=${N_INIT:-8}
INTERVAL=${INTERVAL:-600}
TIME=${TIME:-4:00:00}
MAX_QUEUED=${MAX_QUEUED:-1800}  # Unity takes at most 2000 queued jobs per user
MAX_EMPTY=${MAX_EMPTY:-3}
PY=${PY:-../../.venv/bin/python}
state="$RESULTS_DIR/.watch/$(basename "$RUNS_FILE")"
mkdir -p "$state" "$RESULTS_DIR/logs"
hostname; date; echo "watching $RUNS_FILE: $(wc -l < "$RUNS_FILE") runs, $TIME chunks"
STOP_AFTER=${STOP_AFTER:-86400}  # 24 h at a time: rerun benchmark/watch.sh RUNS_FILE to continue

# forget an array that left the queue, counting those in a row that saved nothing
empty=0
retire() {
    if [[ -n "$(find "$RESULTS_DIR" -mindepth 3 -maxdepth 3 -name 'seed_*.npz' -newer "$1" -print -quit)" ]]; then
        empty=0
    else
        empty=$((empty + 1))
    fi
    rm -f "$(realpath "$1")" "$1"
}

while true; do
    if (( SECONDS > STOP_AFTER )); then
        echo "$(date '+%F %T') stopping after ${STOP_AFTER}s; rerun benchmark/watch.sh $RUNS_FILE to continue"; exit 0
    fi
    # runs held by a queued or running task: line i of an array's jobs file is task i
    : > "$state/inflight"
    ok=1
    for jobs in "$state"/array_*; do
        [[ -e "$jobs" ]] || continue
        if ! tasks=$(squeue -h -r -j "${jobs##*_}" -o %K 2>&1); then
            [[ "$tasks" == *"Invalid job id"* ]] && { retire "$jobs"; continue; }
            ok=0; break  # squeue unreachable: submit nothing this round
        fi
        if [[ -z "$tasks" ]]; then retire "$jobs"; continue; fi
        for t in $tasks; do sed -n "${t}p" "$jobs"; done >> "$state/inflight"
    done
    if (( ! ok )); then echo "$(date '+%F %T') squeue failed: $tasks"; sleep "$INTERVAL"; continue; fi
    if (( empty >= MAX_EMPTY )); then
        echo "$(date '+%F %T') stopping: $empty arrays in a row saved nothing, see $RESULTS_DIR/logs"; exit 1
    fi

    # runs to submit: not complete at BUDGET, not failed, not in flight
    $PY - "$RESULTS_DIR" "$BUDGET" "$RUNS_FILE" "$state/inflight" > "$state/todo" 2> "$state/failed" <<'EOF'
import os, sys
import numpy as np
results, budget, runs, inflight = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
held = set(open(inflight).read().splitlines())
for line in open(runs).read().splitlines():
    method, target, seed = line.split()
    path = f"{results}/{target}/{method}/seed_{seed}.npz"
    if line in held:
        continue
    if os.path.exists(path):
        try:
            saved = np.load(path)
            status, n = str(saved["status"]), len(saved["y"])
        except Exception:
            status, n = "unreadable", 0
        if status == "complete" and n >= budget:
            continue
        if status == "failed":
            print(line, file=sys.stderr)
            continue
    print(line)
EOF
    n_todo=$(wc -l < "$state/todo")
    n_inflight=$(wc -l < "$state/inflight")
    echo "$(date '+%F %T') in flight $n_inflight, to submit $n_todo, failed $(wc -l < "$state/failed")"
    if (( n_todo == 0 && n_inflight == 0 )); then
        echo "done"; exit 0
    fi

    queued=$(squeue -h -r --me | wc -l)
    room=$(( MAX_QUEUED - queued ))
    if (( n_todo > 0 && room > 0 )); then
        jobs=$(mktemp "$state/jobs_XXXXXX")
        head -n "$room" "$state/todo" > "$jobs"
        n=$(wc -l < "$jobs")
        id=$(sbatch --parsable --export=ALL,JOBS_FILE="$jobs",RUNS_PER_TASK=1,BUDGET="$BUDGET",N_INIT="$N_INIT",RESULTS_DIR="$RESULTS_DIR" \
            --array="1-$n" --partition="${PARTITION:-cpu,cpu-preempt}" --cpus-per-task=1 --mem="${MEM:-8G}" \
            --time="$TIME" --job-name=alga-eval ${SBATCH_ARGS:-} \
            --output="$RESULTS_DIR/logs/slurm_%A_%a.out" benchmark/sweep.sh)
        if [[ -n "$id" ]]; then
            # the tasks read $jobs when they start, so it keeps its name
            ln -s "$(basename "$jobs")" "$state/array_${id%%;*}"
            echo "submitted $n runs as array ${id%%;*}"
        fi
    fi
    sleep "$INTERVAL"
done
