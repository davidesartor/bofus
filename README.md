## Overview

Functional Bayesian Optimization (FBO) over sparse RKHS manifolds, following the NeurIPS 2026 paper *Bayesian Optimization on Function Spaces via Sparse RKHS Manifolds*.
Candidates are amplitude vectors on one shared pool of frozen RBF atoms; a GP over functions scores them with log EI, and the pool gains the atoms it spans least after each acquisition.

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
│   ├── rkhs.py          # RBF mixtures, their inner products and the pool Gram matrix
│   ├── gp.py            # GP over amplitudes on the pool: fit and conditioning
│   ├── acquisition.py   # log EI, its optimization and the choice of new pool atoms
│   └── utils.py         # Latin hypercube sampling, rescaling, timing
├── src/targets/         # One file per problem class: ridge, projection, gymnasium
└── tests/
```

## Installation

```bash
# Requires Python 3.12+ and uv (https://docs.astral.sh/uv/getting-started/installation/)
uv sync
```

To use the `bofus` library in another project (core dependencies only; `targets` and scripts are not shipped):

```bash
uv add "bofus @ git+https://github.com/davidesartor/BOFUS@atom_pool"
```

## Running

```bash
uv run scripts/run.py --target_fn gramacylee_ridge --profile matern52 --seed 0 --verbose
```

Targets are `<profile>_ridge` and `<profile>_projection` over the `jaxvlse` profiles (`gramacylee`, `ackley`, `hartmann`, `rosenbrock`, `michalewicz`), and the gymnasium env ids (e.g. `Hopper-v5`) for the closed-loop control tasks.
`--pool_atoms` sets the atoms added per acquisition, `--atoms_per_dim` the atoms of the fitted input weight (0: box weight), and `--m` how many atoms per output a search probe moves.

Results go to `papers/tbd/results/{suite}/{target_fn}/{method}/{profile}/seed_{seed}_m_{m}.npz`, with suite one of `ridges`, `projections`, `openloop`, `closedloop` (override with `--results_dir`).

```bash
uv run scripts/dashboard.py --results_dir papers/tbd/results/sweep  # writes <results_dir>/dashboard.html
```

## Tests

```bash
uv run pytest
```

## License

MIT, see [LICENSE](LICENSE).
