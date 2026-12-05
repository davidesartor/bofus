# Legacy runner (frozen)

The pre-JCGS pipeline, kept so earlier results (`results/tbd/sweep`, `results/neurips`) can be
reproduced, resumed and inspected. It is not maintained: new experiments go through
`benchmark/` (`python -m benchmark.run`, `benchmark/sweep.sh`, `python -m benchmark.summarize`).

Only the import paths changed when it was frozen (targets now live in `benchmark.targets`).
Run from the repository root with the root on the import path:

```bash
PYTHONPATH=. uv run scripts/legacy/run.py --target_fn gramacylee_ridge --profile matern52 --seed 0 --verbose
scripts/legacy/sweep.sh synthetic          # sets PYTHONPATH itself
PYTHONPATH=. uv run scripts/legacy/dashboard.py --results_dir results/neurips
PYTHONPATH=. uv run scripts/legacy/best_videos.py --results_dir results/tbd/sweep
```
