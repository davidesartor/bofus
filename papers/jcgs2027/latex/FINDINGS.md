# Findings: run time, optimizer defaults, running on Unity (Dec 2026)

What we learned while preparing the JCGS sweep, with the numbers behind each decision.
Code references are to branch `jcgs2027`.

## 1. Where ALGA's time goes

- Target evaluations are cheap: under 0.2 s per episode on all 6 gym targets. Run time is
  the method's own overhead.
- Almost all of a BO step is the acquisition optimization, not the GP fit. One step at n = 128,
  before any change:

  | target | raw scoring (512 draws) | 10 restarts x L-BFGS-B | GP fit |
  |---|---|---|---|
  | Pendulum | 1.0 s | 2.5 s | 0.03 s |
  | Swimmer | 1.6 s | 11.7 s | 0.08 s |
  | Ant | 2.4 s | 3.6 s | 0.2 s |

- Each acquisition evaluation computes inner products against all n evaluated functions
  (n k m^2 d atom pairs), so a step grows linearly with n; a restart needs ~200+ evaluations.
- L-BFGS-B overhead itself is negligible: restart time ~= evaluations x cost per evaluation.
- One periodic input dimension cost 5x all non-periodic ones together (the wrapped series).
- Batching the 10 restarts with `vmap` is ~10x *slower* in JAX (the solver's while loops run in
  lockstep); restarts stay sequential (`lax.map`).
- Precomputing the training functions' norms once per step gained nothing: XLA already hoists
  that loop-invariant work. (Tried and reverted.)

## 2. Exact speedups kept (commit 7a60ca7)

- Periodic series by recurrences: ~5 transcendental calls per atom pair instead of ~30, and 3
  terms instead of 4 (error ~1e-17; matches the old series to 3e-14, gradients agree).
- Ambient-RKHS scale: per-atom logs plus one log per atom pair, instead of one per pair and
  dimension.
- Result: Pendulum raw scoring 1.0 -> 0.35 s, restarts 2.5 -> 1.9 s; Ant raw scoring 2.4 ->
  1.2 s; Swimmer restarts only 11.7 -> 10.6 s (the rest is plain arithmetic per evaluation).

## 3. Optimizer defaults: BoTorch 0.18, read from the installed source

| setting | BoTorch 0.18 | ours before | ours now (c4c272a) |
|---|---|---|---|
| acquisition L-BFGS-B iterations | 2000 (`gen_candidates_scipy`) | 200 | 2000 |
| GP fit iterations | 15000 (scipy default, `fit_gpytorch_mll`) | 200 | 15000 |
| relative-decrease stop (factr = 1e7, ftol ~2.2e-9) | on | off | on |
| gradient tolerance, history, line search | 1e-5, 10, 20 | same | same |
| restarts | independent (batched L-BFGS-B fast path) | independent | independent |

- The "200 iterations" figure commonly quoted for BoTorch is a docstring example, not a default.
- `optimize_acqf` has no default for `num_restarts` / `raw_samples`. Our 10 / 512 come from the
  BoTorch tutorials. Ax's defaults are 20 restarts and 1024 raw samples, and Ax does not override
  the 2000 iterations (its comments call its values "rather conservative ... at the expense of
  speed").
- Not replicated: `fit_gpytorch_mll`'s retry of up to 5 fits after an optimization warning.

## 4. Cost of the BoTorch defaults depends on the search space size

Search dimension of the free representation, p = k m (2d + 1) with m = 8:

| target | d | k | p |
|---|---|---|---|
| Pendulum, open loop | 1 | 1 | 24 |
| Pendulum | 2 | 1 | 40 |
| Swimmer, open loop | 1 | 2 | 48 |
| Ant, open loop | 1 | 8 | 192 |
| Swimmer | 8 | 2 | 272 |
| Ant | 27 | 8 | 3520 |

Fixed basis (`fixed_*`): k x 16 amplitudes, at most 128.

One BO step at n ~ 128-131 (random objective; includes crossing into the 256-point buffer):

| | 200 iterations, no ftol | BoTorch defaults |
|---|---|---|
| Pendulum | 7-14 s | 10-18 s; restarts stop after 130-500 iterations |
| Swimmer | 17-23 s | 56-182 s; most restarts run 1250-2000 iterations |
| Ant | 55-147 s | did not finish within 30 minutes |

- Small spaces (p <= 48): the 2000 cap rarely binds, ~1.2x the old cost.
- Large spaces (Ant open loop, Swimmer, Ant): LogEI keeps improving slowly and restarts run
  towards 2000, 5-10x the old cost.
- Neither BoTorch nor Ax changes these settings with the dimension; for high dimensions their
  answer is other methods (SAASBO, TuRBO). If needed, the defensible lever is BoTorch's own
  `options={"maxiter": ...}`, one value for every target, reported.
- Quality vs iteration cap at n = 128 (best -LogEI, lower is better; old settings):

  | cap | Swimmer | Ant open loop | Pendulum | time |
  |---|---|---|---|---|
  | 50 | 3.00 | 0.94 | 2.61 | 1/4 |
  | 100 | 2.94 | 0.89 | 2.60 | 1/2 |
  | 200 | 2.91 | 0.86 | 2.59 | 1 |

- Decision so far: keep the BoTorch defaults, run the pilot at `BUDGET=64`, decide from real
  Unity times.
- Open observation: on Pendulum and Ant several restarts stop after one iteration at the same
  value; they start where LogEI is flat (far from all data). Cheap, but they add nothing.

## 5. Resumable, extendable runs (b747793, 4d58cf2)

- Replaying the method from scratch would cost as much as the run (the overhead dominates), so
  the oracle replays saved runs: recorded values without calling the target, and
  `oracle.cached(name, compute)` returns each method's recorded expensive steps.
- Checkpoint every 5 minutes, atomic writes; a larger `--budget` extends a complete run.
- Every method but `kundu_rand` retraces an uninterrupted run exactly (tested; a run killed at
  84 evaluations and resumed matched a straight 120-evaluation run to 0.0). Ax draws its own
  randomness, so a resumed `kundu_rand` continues as a fresh draw.
- Each run also records its settings, best candidate, per-step diagnostics (`step_*`) and one
  record per launch (host, CPU, git commit, versions, Slurm ids, peak memory). Format in
  `benchmark/README.md`.

## 6. Running on Unity (UMass), from its documentation

- `cpu` and `cpu-preempt` partitions: 5-day maximum, 1-hour default; `cpu` limited to 512 cores
  per PI group. Preempted jobs can be killed after two hours (fine now that runs resume).
- At most 2000 queued and 1000 running jobs per user, at most 1900 tasks per array. The paper's
  2380 runs go in as four arrays, 1480 tasks (the main sweep packs 2 runs per task).
- No `--account` required. Python modules stop at 3.11 and the project needs 3.12: use `uv`,
  which installs its own Python.
- Compute nodes differ: group timings by node type, or pin one with
  `SBATCH_ARGS="--constraint=..."`.
- Locally (4 cores) a single ALGA run on Pendulum took over 10 minutes with the old settings.

## 7. Engineering notes

- The full test suite failed with "Cannot allocate memory" at 5.6 GB resident: not RAM but the
  memory-mapping limit (`vm.max_map_count` = 65530). Every `alga.minimize` compiles fresh
  closures and one test process kept them all; `tests/conftest.py` clears JAX's caches per test
  module. A real run calls `minimize` once and is not affected.
- Run tracking: kept the `.npz` files as the record instead of wandb/MLflow/Aim (rate limits
  with 1000 concurrent jobs, possibly no internet on compute nodes, SQLite/RocksDB stores
  corrupting on shared filesystems). A small `benchmark/status.py` progress check is still
  optional.
