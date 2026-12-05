## Overview

Functional Bayesian Optimization (FBO) over sparse RKHS manifolds, following the NeurIPS 2026 paper *Bayesian Optimization on Function Spaces via Sparse RKHS Manifolds*.
Candidates are RBF mixtures with per-atom lengthscales; a GP over functions scores them with Monte Carlo qLogEI, and the number of atoms grows in stages.

The code, baselines and sweep that reproduce the paper live at tag [`neurips-2026-camera-ready`](../../tree/neurips-2026-camera-ready).

## Repository Structure

```
.
├── scripts/
│   ├── run.py           # Run a single experiment
│   ├── sweep.sh         # Run all targets and seeds (local pool or SLURM)
│   └── dashboard.py     # Build a standalone HTML dashboard from a results dir
├── src/bofus/
│   ├── kernels.py       # Kernel profiles of distance (RBF, Matérn)
│   ├── rkhs.py          # RBF mixtures and distances between functions
│   ├── gp.py            # GP over functions: fit and conditioning
│   ├── acquisition.py   # qLogEI and its optimization
│   └── utils.py         # Latin hypercube sampling, rescaling, timing
├── src/targets/         # One file per problem class: ridge, projection, gymnasium
└── tests/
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
| `targets` | gymnasium control tasks (box2d, mujoco), video recording | `uv sync --no-default-groups --group targets` |
| `baselines` | BoTorch (CPU torch), pycma | `uv sync --no-default-groups --group baselines` |
| `analysis` | pandas, pyarrow, matplotlib, statsmodels, tqdm | `uv sync --no-default-groups --group analysis` |
| `notebooks` | ipykernel, einops, joblib | `uv sync --no-default-groups --group notebooks` |
| `experiments` | `targets` + `baselines` + `analysis`: what a sweep needs | `uv sync --no-default-groups --group experiments` |

The core library (`src/bofus`) needs none of them.

To use the `bofus` library in another project (core dependencies only; `targets` and scripts are not shipped):

```bash
uv add "bofus @ git+https://github.com/davidesartor/bofus@jcgs2027"
```

Minimal use: minimize a functional of u: [0, 2π] → R, here the L2 distance to sin.

```python
import jax
jax.config.update("jax_enable_x64", True)  # before importing bofus
import jax.numpy as jnp
import bofus

xs = jnp.linspace(0.0, 2 * jnp.pi, 64)[:, None]

def objective(u, **kw):  # u(x, **kw) evaluates the candidate at a point x of shape (d,)
    values = jax.vmap(lambda x: u(x, **kw)[0])(xs)
    return jnp.mean((values - jnp.sin(xs[:, 0])) ** 2)

result = bofus.minimize(objective, d=1, k=1, budget=64, x_range=(0.0, 2 * jnp.pi))
print(result.best_y)  # result.best_f is the best RBF mixture found
```

Options include `periodic` (dimensions that wrap), `distance="rkhs" | "l2"`, `fixed_l` (one shared
lengthscale instead of per-atom ones), `m` (atoms), `batch_size`, `resume` and `callback`.

## Running

```bash
uv run scripts/run.py --target_fn gramacylee_ridge --profile matern52 --seed 0 --verbose
```

Targets are `<profile>_ridge` and `<profile>_projection` over the `jaxvlse` profiles (`gramacylee`, `ackley`, `hartmann`, `rosenbrock`, `michalewicz`), and the gymnasium env ids (e.g. `Hopper-v5`) for the closed-loop control tasks.
Ablation: `--fixed_l` shares one lengthscale across atoms.

Results go to `results/neurips/{suite}/{target_fn}/{method}/{profile}/seed_{seed}_m_{m}.npz`, with suite one of `ridges`, `projections`, `openloop`, `closedloop` (override with `--results_dir`).

```bash
uv run scripts/dashboard.py --results_dir results/neurips  # writes <results_dir>/dashboard.html
```

## Tests

```bash
uv run pytest
```

## License

MIT, see [LICENSE](LICENSE).
