## Overview

**ALGA** (Adaptive-Lengthscale Gaussian Atoms): functional Bayesian optimization (FBO), extending sparse RKHS manifolds, following the NeurIPS 2026 paper *Bayesian Optimization on Function Spaces via Sparse RKHS Manifolds*.
Candidates are RBF mixtures with per-atom lengthscales, drawn from a function-space prior and compared in an ambient RKHS (or its L2 limit), on bounded or periodic domains. The surrogate and acquisition are a JAX replica of off-the-shelf BoTorch (SingleTaskGP, analytic LogEI, optimize_acqf), cross-checked against BoTorch in the tests.

The code, baselines and sweep that reproduce the paper live at tag [`neurips-2026-camera-ready`](../../tree/neurips-2026-camera-ready).

## Repository Structure

```
.
├── src/alga/            # The installable library
│   ├── optimize.py       # alga.minimize: the BO loop (representation x geometry), fixed_basis
│   ├── rkhs.py           # RBF mixtures on a box, the function-space prior, RKHS / L2 distances
│   ├── gp.py             # The BoTorch-replica GP: priors, MAP fit, posterior
│   ├── acquisition.py    # Analytic LogEI and its optimization (raw samples, restarts, L-BFGS-B)
│   └── utils.py          # Latin hypercube sampling, rescaling, masking
├── benchmark/            # JCGS experiments, not installed (see benchmark/README.md)
│   ├── targets/          # TARGETS: for now the gymnasium control tasks
│   ├── methods/          # METHODS: ours, the 2x2 cells, random search and one package per baseline
│   ├── oracle.py         # Oracle: evaluates, records, enforces the budget, replays saved runs
│   ├── run.py            # One (method, target, seed) run
│   ├── sweep.sh          # Many runs (local pool or SLURM array)
│   ├── jcgs2027.sh       # Every run of the JCGS paper, as SLURM arrays
│   ├── summarize.py      # Results to parquet
│   ├── figures.py        # Curves and LaTeX tables
│   └── studies/          # Studies without BO: the prior, the L2 limit
├── tests/helpers.py      # Helpers shared by the tests (tests/ridge.py: a cheap test target)
├── tests/alga/          # Library tests, including the cross-check against BoTorch
├── tests/benchmark/      # Harness, target and baseline tests
└── latex/                # Papers
```

## Installation

```bash
# Requires Python 3.12+ and uv (https://docs.astral.sh/uv/getting-started/installation/)
uv sync
```

`uv sync` installs every dependency group. The groups, for a lighter environment:

| Group | Contents | Install alone |
|---|---|---|
| `test` | pytest, plus `targets` and `baselines` (what the test suite imports) | `uv sync --no-default-groups --group test` |
| `targets` | gymnasium control tasks (MuJoCo), video recording | `uv sync --no-default-groups --group targets` |
| `baselines` | BoTorch (CPU torch), pycma | `uv sync --no-default-groups --group baselines` |
| `analysis` | pandas, pyarrow, matplotlib, statsmodels, tqdm | `uv sync --no-default-groups --group analysis` |
| `notebooks` | ipykernel, einops, joblib | `uv sync --no-default-groups --group notebooks` |
| `experiments` | `targets` + `baselines` + `analysis`: what a sweep needs | `uv sync --no-default-groups --group experiments` |

The core library (`src/alga`) needs none of them; `benchmark/` needs `experiments`.

To use the `alga` library in another project (core dependencies only; `benchmark/` and scripts are not shipped):

```bash
uv add "alga-bo @ git+https://github.com/davidesartor/bofus@jcgs2027"
```

Minimal use: minimize a functional of u: [0, 2π] → R, here the L2 distance to sin.

```python
import jax
jax.config.update("jax_enable_x64", True)  # before importing alga
import jax.numpy as jnp
import alga

xs = jnp.linspace(0.0, 2 * jnp.pi, 64)[:, None]

def objective(u):  # u(x) evaluates the candidate at a point x of shape (d,)
    values = jax.vmap(lambda x: u(x)[0])(xs)
    return jnp.mean((values - jnp.sin(xs[:, 0])) ** 2)

result = alga.minimize(objective, d=1, k=1, budget=64, x_range=(0.0, 2 * jnp.pi), periodic=(True,))
print(result.best_y)  # result.best_f is the best RBF mixture found
```

Candidates are `alga.rkhs.RBFMixture`s that carry their box and periodic dimensions. Options
include `representation="free" | "fixed"`, `geometry="rkhs" | "l2" | "ard"`, `sampler="prior" |
"uniform"`, `fixed_l` (one shared lengthscale instead of per-atom ones), `m` (atoms), `n_init`,
`raw_samples`, `num_restarts`, `include_zero` and `callback`.

## Running

```bash
uv run python -m benchmark.run --method ours --target Pendulum-v1 --seed 0 --budget 64
METHODS="ours cmaes" SEEDS=20 benchmark/sweep.sh   # SLURM=1 for an array job
BUDGET=64 PILOT=1 benchmark/jcgs2027.sh             # every run of the paper on Slurm, see the script
uv run python -m benchmark.summarize                # results/jcgs2027/{traces,runs}.parquet
uv run python -m benchmark.figures                  # results/jcgs2027/figures
```

Runs resume and extend (`BUDGET=64` first, `BUDGET=256` later). What each run records, and the
harness in general: [benchmark/README.md](benchmark/README.md). Which run answers which question:
[latex/jcgs2027/EXPERIMENTS.md](latex/jcgs2027/EXPERIMENTS.md). The NeurIPS runner and dashboard
remain at tag `neurips-2026-camera-ready`.

## Tests

```bash
uv run pytest
```

## License

MIT, see [LICENSE](LICENSE).
