## Overview

**ALGA** (Adaptive-Lengthscale Gaussian Atoms): functional Bayesian optimization (FBO), extending sparse RKHS manifolds, following the NeurIPS 2026 paper *Bayesian Optimization on Function Spaces via Sparse RKHS Manifolds*.
Candidates are RBF mixtures with per-atom lengthscales, drawn from a function-space prior and compared in L2 on the domain (or in an ambient RKHS), on bounded or periodic domains. The surrogate and acquisition are off-the-shelf BoTorch (SingleTaskGP, analytic LogEI, optimize_acqf), with a Matérn-5/2 kernel (Matérn-3/2 or RBF via `Method.kernel`) applied to the function-space distances.

The code, baselines and sweep that reproduce the paper live at tag [`neurips-2026-camera-ready`](https://github.com/davidesartor/bofus/tree/neurips-2026-camera-ready).

## Repository Structure

```
.
├── src/alga/            # The installable library
│   ├── optimize.py       # alga.minimize and the ask/tell alga.Optimizer
│   ├── methods.py        # Method, the combination of a space, a draw and a geometry; OURS
│   ├── spaces.py         # Parameter spaces of RBF mixtures and their draws
│   ├── geometry.py       # Distances between mixtures: L2, ambient RKHS, or ARD on the parameters
│   ├── sampling.py       # The matched RKHS sampler behind the function-space prior
│   ├── rkhs.py           # RBF mixtures on a box, the function-space prior, RKHS / L2 distances
│   ├── gp.py             # BoTorch's SingleTaskGP, optionally on function-space distances
│   ├── acquisition.py    # Analytic LogEI maximized by BoTorch's optimize_acqf
│   ├── utils.py          # Sobol sampling, rescaling, dtype constants
│   └── targets/          # Test problems: ridges, projections, gymnasium control
├── tests/                # alga/ and targets/ tests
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
uv add alga-fbo  # or: pip install alga-fbo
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

result = alga.minimize(objective, d=1, k=1, budget=64, domain=alga.Domain(0.0, 2 * math.pi, (True,)))
print(result.best_y)  # result.best_f is the best RBF mixture found
```

Candidates are `alga.RBFMixture`s: batched RBF mixtures that carry their `alga.Domain`
(box and periodic dimensions). When evaluations happen elsewhere, drive the loop yourself:

```python
optimizer = alga.Optimizer(d=1, k=1, domain=alga.Domain(0.0, 2 * math.pi, (True,)))
for _ in range(64):
    u = optimizer.ask()  # ask several times to evaluate in parallel
    optimizer.tell(u, objective(u))
result = optimizer.result()
```

Telling a recorded history to a fresh `Optimizer` resumes a run. Other methods combine the specs of
`alga.spaces` and `alga.geometry`, e.g. one with a fixed basis compared by BoTorch's ARD kernel:

```python
from dataclasses import replace
from alga.geometry import ARD
from alga.methods import OURS
from alga.spaces import FixedAmplitudes, Uniform

method = replace(OURS, space=FixedAmplitudes(m=16), draw=Uniform(), geometry=ARD())
result = alga.minimize(objective, d=1, k=1, budget=64, method=method)
```

`papers/jcgs2027/benchmark/methods/ours.py` lists the paper's ablations this way.

The test problems are in `alga.targets`; the control tasks need the `targets` extra
(`uv add "alga-fbo[targets]"`):

```python
from alga.targets import TARGETS

target = TARGETS["hartmann_ridge"]()
result = alga.minimize(target, d=target.d, k=target.k, budget=64)
```

## Tests

```bash
uv run pytest
```

## License

MIT, see [LICENSE](https://github.com/davidesartor/bofus/blob/main/LICENSE).
