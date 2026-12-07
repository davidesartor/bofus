# Benchmark (JCGS 2027 experiments)

Everything the paper's experiments need, on top of the `alga` library. Not installed: run it
from the repository root (`python -m benchmark.run`). Every method, ours and baselines, runs
through the same harness, so budgets, timings and results are recorded identically.

- `targets/__init__.py`: `TARGETS`, name -> constructor. For now only `targets/gymnasium.py`:
  Pendulum, Swimmer and Ant, each closed loop (`Pendulum-v1`) and open loop
  (`Pendulum-v1-open-loop`); the other problem areas come later. A target has `d`, `k`, `optimum` (or None), optionally
  `periodic`, and is called as `target(u)`, where the candidate evaluates as `u(x)`.
- `oracle.py`: `X_RANGE = (-1, 1)`, the box of every target, and `Oracle(target, budget, n_init)`.
  The oracle is all a method may know: `d`, `k`, `periodic`, `budget`, `n_init` (not the
  optimum); `oracle(u)` evaluates a candidate, records value, time and the candidate, and raises
  `BudgetExhausted` once the budget is spent. Built from a saved run, it replays it: recorded
  values without calling the target, and `oracle.cached(name, compute)` returns the recorded
  results of a method's expensive steps. `oracle.log(...)` records per-step diagnostics.
- `methods/__init__.py`: `METHODS`, name -> `run(key, oracle)`; variants are
  `functools.partial` of a method's `run`. One name is one method and one results folder.
- `run.py`, `sweep.sh`, `jcgs2027.sh`, `summarize.py`, `figures.py`: one run, many runs, every
  run of the paper, results to parquet, curves and LaTeX tables.
- `studies/prior.py`, `studies/l2_limit.py`: the studies without BO (EXPERIMENTS.md E2 A, E3).

Methods (`methods/`, the full list and the question each answers in
`latex/jcgs2027/EXPERIMENTS.md`):
- `ours.py`: `alga.minimize` on the oracle. `ours` (free atoms, ambient RKHS, our prior); the
  one-change ablations `ours_fixed_l` (one shared lengthscale at the prior median: the NeurIPS
  method), `ours_l2`, `ours_uniform`, `ours_no_periodic`, `ours_no_zero`; the other cells of the 2x2 design,
  `fixed_ard`, `fixed_rkhs`, `free_ard` (`ours` is `free_rkhs`); and the supplement's sampler
  variants (`ours_init_uniform`, `ours_raw_uniform`, `ours_sigma0_*`, `ours_coverage_*`).
- `random_prior.py`, `random_uniform.py`, `random_gp.py`: random search with our prior,
  uniform parameter draws, or GP (Matern-5/2) sample paths.
- one package per baseline (`cmaes`, `ffbo`, `kundu` (`kundu_rand`), `shilton`, `vien`), each
  with a README on its source and settings.

Candidates built from RBF atoms use `alga.rkhs.RBFMixture.sample` (the function-space prior)
and `alga.fixed_basis` (m atoms at Latin hypercube centers with the prior's coverage
lengthscale, zero amplitudes: `basis.replace(a=...)`), both on `X_RANGE` with the oracle's
periodic dimensions.

Scripts:
```bash
uv run python -m benchmark.run --method ours --target Pendulum-v1 --seed 0 --budget 64
METHODS="ours fixed_ard cmaes" SEEDS=20 benchmark/sweep.sh   # SLURM=1 for an array job
BUDGET=64 benchmark/jcgs2027.sh        # every run of the paper (Slurm; PILOT=1 first)
uv run python -m benchmark.summarize   # results/jcgs2027/{traces,runs}.parquet
uv run python -m benchmark.figures     # results/jcgs2027/figures/{curves.pdf,results.tex,timings.tex}
```

## Results

`results/jcgs2027/{target}/{method}/seed_{seed}.npz`, one per run:
- `y`, `eval_time` (inside the target), `wall_time` (since the run started) per evaluation;
- `status` (`complete`, `partial` while checkpointing, `returned early`, `failed`), `budget`,
  `n_init`, `method`, `target`, `seed`, `optimum` (NaN when unknown);
- `settings`: the method's fixed settings (JSON, a variant's partial keywords);
- `best` (pickled candidate) and `best_index`;
- `step_*`: per-step diagnostics (ours: LogEI at the suggestion, restarts moved, L-BFGS-B
  iterations, GP lengthscales, mean and noise);
- `segments`: one record per launch (JSON: first evaluation, host, CPU, git commit, package
  versions, Slurm ids, peak memory), so timings can leave out replays and group by node type;
- `state`: what the oracle needs to replay the run.

Runs resume and extend. A live run checkpoints every 5 minutes; running it again continues it
from the last checkpoint, or from its end when `--budget` is larger, replaying the saved
evaluations and cached steps without recomputing them. Every method but `kundu_rand` then
retraces an uninterrupted run exactly (`tests/benchmark/test_resume.py`); Ax draws its own
randomness, so a resumed `kundu_rand` continues as a fresh draw. Complete runs are skipped and
failed runs start over.

