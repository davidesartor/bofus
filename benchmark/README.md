# Benchmark (JCGS 2027 experiments)

Everything the paper's experiments need, on top of the `bofus` library. Not installed: run it
from the repository root (`python -m benchmark.run`). Every method, ours and baselines, runs
through the same harness, so budgets, timings and results are recorded identically.

- `problem.py`: `TARGETS` and `make_problem(name, budget, n_init)`. A `Problem` is all a
  method may know: d, k, input box, periodic dims, budget, n_init (and the optimum, for
  regret only).
- `oracle.py`: `Oracle(u)` evaluates a candidate function, records value, time and the
  candidate, and raises `BudgetExhausted` once the budget is spent.
- `registry.py`: `@register(name)` for `run(key, oracle, problem, **hparams)`; every module in
  `methods/` registers on import.
- `design.py`: shared pieces: `initial_design` (function-space prior draws), `fixed_basis`
  (the basis every fixed-basis method uses), parameter ranges.
- `configs.py`: named `(method, hparams)` configurations; the name is the results folder.
- `targets/`: one module per problem class (ridge, projection, gymnasium, physics/).

Methods (`methods/`):
- `ours.py`: our full method through `bofus.minimize` (`ours`, `ours_l2`, `ours_fixed_l*` = NeurIPS method).
- `shared.py`: the 2x2 cells on a JAX copy of BoTorch's loop (`cell_{fixed,free}_{ard,rkhs}`).
- one package per baseline (`botorch_fixed`, `cmaes`, `ffbo`, `kundu`, `shilton`, `vien`,
  `random_prior`), each with a README on its source and settings.

Scripts:
```bash
uv run python -m benchmark.run --config ours --target ackley_ridge --seed 0
CONFIGS="ours cell_fixed_ard cmaes" SEEDS=20 benchmark/sweep.sh   # SLURM=1 for an array job
uv run python -m benchmark.summarize   # results/jcgs2027/{traces,runs}.parquet
```
