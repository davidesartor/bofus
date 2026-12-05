# Benchmark (JCGS 2027 experiments)

Everything the paper's experiments need, on top of the `bofus` library. Not installed: run it
from the repository root (`python -m benchmark.run`). Every method, ours and baselines, runs
through the same harness, so budgets, timings and results are recorded identically.

- `targets/__init__.py`: `TARGETS`, name -> constructor; one module per problem class (ridge,
  projection, gymnasium, physics/). A target has `d`, `k`, `optimum` (or None), optionally
  `periodic`, and is called as `target(u)`, where the candidate evaluates as `u(x)`.
- `oracle.py`: `X_RANGE = (-1, 1)`, the box of every target, and `Oracle(target, budget, n_init)`.
  The oracle is all a method may know: `d`, `k`, `periodic`, `budget`, `n_init` (not the
  optimum); `oracle(u)` evaluates a candidate, records value, time and the candidate, and raises
  `BudgetExhausted` once the budget is spent.
- `methods/__init__.py`: `METHODS`, name -> `run(key, oracle)`; variants are
  `functools.partial` of a method's `run`. One name is one method and one results folder.
- `run.py`, `sweep.sh`, `summarize.py`: one run, many runs, results to parquet.

Methods (`methods/`):
- `ours.py`: `bofus.minimize` on the oracle. `ours` (free atoms, ambient RKHS), `ours_l2`,
  `ours_uniform` (uniform instead of prior draws), `ours_fixed_l*` (the NeurIPS method, one
  fixed lengthscale) and the other cells of the 2x2 design, `fixed_ard`, `fixed_rkhs`,
  `free_ard` (`ours` is `free_rkhs`).
- `random_prior.py`, `random_uniform.py`: random search with prior or uniform parameter draws.
- one package per baseline (`botorch_fixed`, `cmaes` / `cmaes_ipop`, `ffbo`, `kundu`
  (`kundu_rand`, `kundu_asm`), `shilton`, `vien`), each with a README on its source and settings.

Candidates built from RBF atoms use `bofus.rkhs.RBFMixture.sample` (the function-space prior)
and `bofus.fixed_basis` (m atoms at Latin hypercube centers with the prior's coverage
lengthscale, zero amplitudes: `basis.replace(a=...)`), both on `X_RANGE` with the oracle's
periodic dimensions.

Scripts:
```bash
uv run python -m benchmark.run --method ours --target ackley_ridge --seed 0
METHODS="ours fixed_ard cmaes" SEEDS=20 benchmark/sweep.sh   # SLURM=1 for an array job
uv run python -m benchmark.summarize   # results/jcgs2027/{traces,runs}.parquet
```
