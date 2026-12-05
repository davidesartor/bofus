# `botorch_fixed`: off-the-shelf BoTorch on a fixed RBF basis

"The usual practice" baseline for functional BO: fix a basis, then run vanilla BO on the
coefficient vector. The candidate function for coefficients `a` (shape `(k, m)`) is
`basis.mixture(a)`, with `basis = evaluation.fixed_basis(jax.random.fold_in(key, 0), problem, m)`,
the basis shared with the other fixed-basis methods (m RBF atoms per output at Latin
hypercube locations, one shared squared lengthscale). BoTorch sees a `k*m`-dimensional box
`evaluation.design.A_RANGE ** (k*m)` = `[-3, 3] ** (k*m)`.

## Off-the-shelf

BoTorch as shipped on PyPI, with the settings its documentation and tutorials use, and no
tuning of anything for these targets: default model, default priors, default likelihood,
default fitting, the tutorial optimizer settings. The only choices made here are those the
API forces (bounds, initial design size from `problem.n_init`) and a thread count, which
changes speed, not results.

## Versions (tested)

| package | version |
|---|---|
| botorch | 0.18.1 |
| gpytorch | 1.15.2 |
| linear-operator | 0.6.1 |
| torch | 2.15.0 (CPU, float64) |
| scipy | 1.17.1 |
| python | 3.12.3 |

BoTorch is not a project dependency: install it with `uv pip install botorch`. The import
is inside `run`, so `import baselines` works without it.

## Settings and sources

| setting | value | source |
|---|---|---|
| model | `SingleTaskGP(train_X, train_Y, input_transform=..., outcome_transform=...)`, no kernel, mean or likelihood arguments | [BoTorch README / Getting started](https://github.com/pytorch/botorch#getting-started), [Models docs](https://botorch.org/docs/models) |
| kernel | BoTorch default: `RBFKernel` with ARD, lengthscale prior `LogNormal(sqrt(2) + log(D)/2, sqrt(3))` (dimension-scaled prior of Hvarfner et al., 2024), lengthscale constraint `> 0.025`; `ConstantMean` | BoTorch >= 0.12 default (`get_covar_module_with_dim_scaled_prior`) |
| likelihood | BoTorch default: `GaussianLikelihood` with `LogNormal(-4, 1)` noise prior, noise `> 1e-4` | BoTorch default (`get_gaussian_likelihood_with_lognormal_prior`) |
| input transform | `Normalize(d=D, bounds=bounds)` with the known coefficient box | README / Getting started (`Normalize`); `bounds` is the documented argument for known bounds |
| outcome transform | `Standardize(m=1)` (also the BoTorch default; passed explicitly) | README / Getting started |
| fitting | `fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))`, defaults (L-BFGS-B, up to 5 attempts with hyperparameters resampled from their priors) | README / Getting started |
| refit | new model fitted from scratch on all data every iteration | every BoTorch tutorial loop |
| acquisition | analytic `LogExpectedImprovement(model, best_f=train_Y.max())`, q = 1 | README / Getting started |
| acqf optimizer | `optimize_acqf(acqf, bounds, q=1, num_restarts=10, raw_samples=512, options={"batch_limit": 5, "maxiter": 200})` | [Closed-loop BO tutorial](https://botorch.org/docs/tutorials/closed_loop_botorch_only) (`NUM_RESTARTS = 10`, `RAW_SAMPLES = 512`, same `options`) |
| initial design | `problem.n_init` points of a scrambled Sobol sequence, `draw_sobol_samples(bounds, n=n_init, q=1, seed=seed)` | `botorch.utils.sampling.draw_sobol_samples`, as in the BoTorch tutorials (Sobol initial designs) |
| minimization | the GP models `-y` | BoTorch maximizes |
| dtype | `torch.float64` on CPU | BoTorch recommends double precision |
| seeding | `seed = randint(fold_in(key, 1), 0, 2**31 - 1)`; `torch.manual_seed(seed)` and the Sobol seed | deterministic from the JAX key |

The README example uses `num_restarts=5, raw_samples=20`; that is a toy 2-d example, so we
use the closed-loop tutorial's values, which BoTorch's tutorials use for real problems.

Hyperparameters exposed to `scripts/evaluate.py --hparams`:

- `m` (default 16): atoms per output; the BO dimension is `D = k*m`.
- `num_threads` (default 1): `torch.set_num_threads`; `None` keeps torch's default. Only a
  speed setting. With several runs per machine, torch's default thread pool made the tiny
  GP linear algebra here about 1000x slower (a 8x8 Cholesky took 34 ms instead of 4 us).

## Budget and failure handling

- Every evaluation, the Sobol design included, goes through `oracle(basis.mixture(a))` and
  counts toward `problem.budget`; `BudgetExhausted` propagates to the harness.
- GP fitting: `fit_gpytorch_mll` already handles numerical trouble the BoTorch way (it
  retries up to 5 times from hyperparameters sampled from their priors, and on a total
  failure rolls back to the initial hyperparameters and raises `ModelFittingError`). On
  `ModelFittingError` we warn (`RuntimeWarning`) and use the model at the initial
  hyperparameters for that iteration. No iteration is skipped. In the tests no warning is
  raised.
- Non-finite objective values (none on the synthetic targets) are counted in the budget
  but left out of the GP training data, with a `RuntimeWarning`.
