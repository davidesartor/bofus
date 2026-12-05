"""Off-the-shelf BoTorch BO on the coefficients of a fixed RBF basis. See README.md."""

import warnings

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Key

import bofus
from benchmark import X_RANGE, Oracle

A_RANGE = (-3.0, 3.0)  # coefficient box, as bofus.minimize's amplitudes

# optimize_acqf settings of the BoTorch closed-loop tutorial (closed_loop_botorch_only)
NUM_RESTARTS = 10
RAW_SAMPLES = 512
OPTIONS = {"batch_limit": 5, "maxiter": 200}


def run(key: Key, oracle: Oracle, m: int = 16, num_threads: int | None = 1) -> None:
    """SingleTaskGP + analytic LogEI (q=1) on the k*m coefficients of bofus.fixed_basis.

    num_threads sets torch's intra-op threads (None keeps torch's default). It changes only
    speed: the GPs here are tiny, and with several runs per machine torch's default thread
    pool makes them orders of magnitude slower.
    """
    # imported here so that `import benchmark.methods` works without BoTorch installed
    import torch
    from botorch.acquisition import LogExpectedImprovement
    from botorch.exceptions import ModelFittingError
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Normalize, Standardize
    from botorch.optim import optimize_acqf
    from botorch.utils.sampling import draw_sobol_samples
    from gpytorch.mlls import ExactMarginalLogLikelihood

    if num_threads is not None:
        torch.set_num_threads(num_threads)
    basis = bofus.fixed_basis(jr.fold_in(key, 0), oracle.d, oracle.k, m, X_RANGE, oracle.periodic)
    k = oracle.k
    dim = k * m
    seed = int(jr.randint(jr.fold_in(key, 1), (), 0, 2**31 - 1))
    torch.manual_seed(seed)
    tkw = dict(dtype=torch.float64, device=torch.device("cpu"))
    bounds = torch.tensor([[A_RANGE[0]] * dim, [A_RANGE[1]] * dim], **tkw)

    X: list = []
    Y: list[float] = []  # -y, BoTorch maximizes

    def evaluate(x) -> None:
        x = x.detach().reshape(dim)
        a = jnp.asarray(x.cpu().numpy().reshape(k, m))
        y = oracle(basis.replace(a=a))  # raises BudgetExhausted, the harness catches it
        X.append(x)
        Y.append(-y)

    # initial design: scrambled Sobol over the coefficient box, counted in the budget
    for x in draw_sobol_samples(bounds, n=oracle.n_init, q=1, seed=seed).squeeze(1):
        evaluate(x)

    while True:
        y_all = torch.tensor(Y, **tkw)
        ok = torch.isfinite(y_all)
        if not bool(ok.all()):
            warnings.warn(
                f"botorch_fixed: {int((~ok).sum())} non-finite observations left out of the GP",
                RuntimeWarning,
            )
        train_X = torch.stack(X)[ok]
        train_Y = y_all[ok].unsqueeze(-1)

        gp = SingleTaskGP(
            train_X,
            train_Y,
            input_transform=Normalize(d=dim, bounds=bounds),
            outcome_transform=Standardize(m=1),
        )
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        try:
            fit_gpytorch_mll(mll)
        except ModelFittingError:
            # fit_gpytorch_mll already retried with hyperparameters resampled from their
            # priors and rolled back to the initial state; go on with that model
            warnings.warn(
                "botorch_fixed: every GP fit attempt failed, using the initial hyperparameters",
                RuntimeWarning,
            )
            gp.eval()

        acqf = LogExpectedImprovement(model=gp, best_f=train_Y.max())
        candidate, _ = optimize_acqf(
            acqf,
            bounds=bounds,
            q=1,
            num_restarts=NUM_RESTARTS,
            raw_samples=RAW_SAMPLES,
            options=OPTIONS,
        )
        evaluate(candidate)
