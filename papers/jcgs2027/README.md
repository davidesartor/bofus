# JCGS 2027: functional Bayesian optimization with ALGA

Benchmark harness, baselines and every run and figure of the JCGS 2027 paper. The method is the
`alga` library at the repository root; this folder is a uv workspace member that uses it.
Run every command below from this folder.

## Layout

```
├── benchmark/        # The harness: methods/ (ours, random search and the baselines), oracle, run, sweep, summarize
├── docs/             # Interactive pages: prior samples, the periodic kernel
├── experiments/      # The paper: launch.sh (every run), figures.py, the prior and L2-limit studies
├── latex/            # The paper (its appendices document the harness, the baselines and the benchmark problems) and figures
└── tests/            # Harness and baseline tests; helpers.py and ridge.py (a cheap test target)
```

## Installation

```bash
# Requires Python 3.12+ and uv (https://docs.astral.sh/uv/getting-started/installation/)
uv sync
```

## Running

```bash
uv run python -m benchmark.run --method ours --target Pendulum-v1 --seed 0 --budget 64
METHODS="ours" SEEDS=20 benchmark/sweep.sh         # SLURM=1 for an array job
BUDGET=64 PILOT=1 experiments/launch.sh            # every run of the paper on Slurm, see the script
uv run python -m benchmark.summarize                # results/{traces,runs}.parquet
uv run python -m experiments.figures                # results/figures
```

Runs resume and extend (`BUDGET=64` first, `BUDGET=256` later). What each run records, the harness, which
run answers which question and the settings of each baseline: appendices of `latex/main.tex`.

## Tests

```bash
uv run pytest
```

## License

MIT, see [LICENSE](LICENSE).
