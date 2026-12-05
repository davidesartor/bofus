# `cmaes`: CMA-ES on the coefficients of a fixed RBF basis

A non-model-based black-box reference. CMA-ES (Hansen and Ostermeier 2001; Hansen 2016,
"The CMA Evolution Strategy: A Tutorial", arXiv:1604.00772) searches the k*m coefficients
`a` of the shared fixed basis `bofus.fixed_basis(jax.random.fold_in(key, 0), d, k, m, X_RANGE, periodic)`;
the candidate function is `basis.mixture(a.reshape(k, m))`, evaluated only through the
oracle. The basis key is the same as in the other fixed-basis baselines, so for a given
seed all of them search the same basis.

Implementation: the reference implementation pycma (PyPI package `cma`, by Nikolaus Hansen),
used as shipped and not vendored. Developed and tested with **pycma 4.6.0**.
Install with `uv pip install cma`; the import is lazy, so `import baselines` works without it.

- Code: https://github.com/CMA-ES/pycma
- API docs: https://cma-es.github.io/apidocs-pycma/
- Practical hints (initial values): https://cma-es.github.io/cmaes_sourcecode_page.html#practical

## Settings

| Setting | Value | Source |
|---|---|---|
| search dimension n | k*m, `m = 16` by default (hyperparameter `m`) | task design, shared fixed basis |
| bounds | `A_RANGE = (-3, 3)` per coefficient, via pycma's `bounds` option | `A_RANGE` in `cmaes/__init__.py` |
| boundary handling | pycma default `BoundaryHandler='BoundTransform'` (candidates from `ask()` are always feasible) | `cma.CMAOptions()` |
| population size | pycma default `4 + floor(3 ln n)` (12 for n = 16, 14 for n = 32) | `cma.CMAOptions()` `popsize` |
| all other strategy parameters | pycma defaults (active CMA, recombination weights, learning rates, step-size adaptation, termination criteria) | `cma.CMAOptions()` |
| initial mean x0 | uniform in the box `[-3, 3]^n` | Hansen's practical hints: for an optimum expected in `[a, b]^n`, choose x0 uniformly at random in `[a, b]^n`; pycma `fmin2` docstring recommends a different (callable) x0 per restart |
| initial step size sigma0 | `0.25 * (3 - (-3)) = 1.5` | pycma `fmin2` docstring: "sigma0 should be about 1/4th of the search domain width"; `CMAEvolutionStrategy` docstring: optimum expected within x0 +- 3 sigma0 (the practical hints suggest 0.3(b - a), same order) |
| seed | integer in `[1, 2^31 - 1)` drawn from `fold_in(key, 1)`; x0 drawn from a numpy Generator seeded from the same key | deterministic per seed; pycma treats 0/None as "seed from time" |
| logging | `verbose=-9, verb_disp=0, verb_log=0` | silences console output and `outcmaes/` files; not algorithmic |

Note that pycma seeds the *global* `numpy.random` state with `seed` (its default `randn`).

## Budget

There is no separate initial design: `oracle.n_init` is ignored, and every candidate
evaluated by CMA-ES, the first generation included, counts toward `oracle.budget`.
The ask/tell loop runs until the oracle raises `BudgetExhausted`; a generation interrupted
by it is never told to CMA-ES (the exception propagates out of the generation).

If pycma's own termination criteria (`es.stop()`) trigger before the budget is spent,
`cmaes` starts an independent restart with the same default settings, a fresh uniform x0
and `seed + 1` (as pycma's `fmin` does), without increasing the population size, so the
method never returns early. With the budgets used here this is not expected to happen.

## Restarts: `cmaes_ipop` (option, not the default)

For multimodal problems IPOP-CMA-ES (Auger and Hansen 2005: restarts with the population
size doubled each time) or BIPOP-CMA-ES (Hansen 2009) is commonly recommended. It is
listed separately as `cmaes_ipop` and implemented only with pycma's own API:
`cma.fmin2(f, x0, sigma0, options, restarts=9, incpopsize=2, bipop=False)`, with the
same basis, bounds, sigma0, seed and options as `cmaes`, and x0 passed as a callable so
each restart starts from a fresh uniform point. Hyperparameters: `m` (16) and
`restarts` (9, the value in pycma's docstring examples). Up to the first restart it is
identical to `cmaes`; with small budgets (a few hundred evaluations in 16+ dimensions)
restarts rarely trigger, so the two usually coincide.

```
uv run python -m benchmark.run --method cmaes --target ackley_ridge --seed 0
uv run python -m benchmark.run --method cmaes_ipop --target ackley_ridge --seed 0
```
