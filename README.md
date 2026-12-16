## Overview

**ALGA** (Adaptive-Lengthscale Gaussian Atoms): functional Bayesian optimization (FBO), extending sparse RKHS manifolds, following the NeurIPS 2026 paper *Bayesian Optimization on Function Spaces via Sparse RKHS Manifolds*.
Candidates are RBF mixtures with per-atom lengthscales, drawn from a function-space prior and compared in an ambient RKHS (or its L2 limit), on bounded or periodic domains. The surrogate and acquisition are off-the-shelf BoTorch (SingleTaskGP, analytic LogEI, optimize_acqf), with the stock RBF kernel applied to the function-space distances.

The code, baselines and sweep that reproduce the paper live at tag [`neurips-2026-camera-ready`](../../tree/neurips-2026-camera-ready).

## Repository Structure

```
.
├── src/alga/            # The installable library
│   ├── optimize.py       # alga.minimize: the BO loop (representation x geometry), fixed_basis
│   ├── rkhs.py           # RBF mixtures on a box, the function-space prior, RKHS / L2 distances
│   ├── gp.py             # BoTorch's SingleTaskGP, optionally on function-space distances
│   ├── acquisition.py    # Analytic LogEI maximized by BoTorch's optimize_acqf
│   └── utils.py          # Latin hypercube sampling, rescaling, dtype constants
├── tests/                # alga/ tests; ridge.py (a cheap test target)
├── docs/                 # Interactive pages: prior samples, the periodic kernel
└── papers/               # One folder per paper, each a uv workspace member with its own README
    └── jcgs2027/         # Benchmark harness, baselines, every run and figure of the JCGS paper
```

## Installation

```bash
# Requires Python 3.12+ and uv (https://docs.astral.sh/uv/getting-started/installation/)
uv sync
```

`uv sync` also installs the `test` (pytest) and `notebooks` (ipykernel, einops, joblib) groups; the
library itself needs neither.

To use the `alga` library in another project:

```bash
uv add "alga-fbo @ git+https://github.com/davidesartor/bofus@jcgs2027"
```

Minimal use: minimize a functional of u: [0, 2π] → R, here the L2 distance to sin.

```python
import math
import torch
import alga

torch.set_default_dtype(torch.float64)
xs = torch.linspace(0.0, 2 * math.pi, 64)[:, None]

def objective(u):  # u(x) evaluates the candidate at points x of shape (..., d), giving (..., k)
    return float(torch.mean((u(xs)[:, 0] - torch.sin(xs[:, 0])) ** 2))

result = alga.minimize(objective, d=1, k=1, budget=64, x_range=(0.0, 2 * math.pi), periodic=(True,))
print(result.best_y)  # result.best_f is the best RBF mixture found
```

Candidates are `alga.rkhs.RBFMixture`s that carry their box and periodic dimensions. Options
include `representation="free" | "fixed"`, `geometry="rkhs" | "l2" | "ard"`, `sampler="prior" |
"uniform"`, `fixed_l` (one shared lengthscale instead of per-atom ones), `m` (atoms), `n_init`,
`raw_samples`, `num_restarts`, `include_zero` and `callback`.

## Tests

```bash
uv run pytest
```

## License

MIT, see [LICENSE](LICENSE).
