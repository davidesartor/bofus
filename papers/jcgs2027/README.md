# JCGS 2027: functional Bayesian optimization with ALGA

Benchmark harness, baselines and every run and figure of the JCGS 2027 paper. The method is the
`alga` library at the repository root; this folder is a uv workspace member that uses it.
Run every command below from this folder.

## Layout

```
├── benchmark/        # The harness: methods/ (ours, random search and the baselines), oracle, run, sweep, view, summarize
├── launch.sh         # Every run of the paper
├── studies/          # Small computations without a BO sweep: sampler, reach, cost, l2_limit -> studies/data
├── figures/          # One script per figure of the paper; results.py makes the sweep's figures and tables
├── latex/            # The paper, its supplement and their figures
├── SHORTLIST.md      # Planned test problems
└── tests/            # Harness and baseline tests; helpers.py samples random candidates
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
BUDGET=64 PILOT=1 ./launch.sh                      # every run of the paper on Slurm, see the script
uv run python benchmark/view.py                     # interactive view of the sweep, live from results/
uv run python -m benchmark.summarize                # results/{traces,runs}.parquet
uv run python -m figures.results                    # results/figures
sbatch studies/studies.sbatch sampler               # studies/data, also reach, cost, l2_limit (mkdir -p logs first)
uv run python -m figures.draws                      # latex/figures/draws.pdf, one script per figure
```

Runs resume and extend (`BUDGET=64` first, `BUDGET=256` later). What each run records, the harness, which
run answers which question and the settings of each baseline: the supplement, `latex/supplement.tex`.

## Tests

```bash
uv run pytest
```

## License

MIT, see [LICENSE](../../LICENSE).
