"""SingleTaskGP with a Matérn or RBF kernel fit by fit_gpytorch_mll, optionally on feature distances."""

import math
from typing import Callable, Literal, NamedTuple, get_args

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.constraints import GreaterThan
from botorch.models.utils.gpytorch_modules import get_covar_module_with_dim_scaled_prior
from gpytorch.kernels import Kernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import LogNormalPrior
from jaxtyping import Float
from torch import Tensor

# squared feature differences between two batches of unit-cube points
Features = Callable[
    [Float[Tensor, "... n1 p"], Float[Tensor, "... n2 p"]], Float[Tensor, "... n1 n2 D"]
]


Family = Literal["matern52", "matern32", "rbf"]


class DistanceKernel(Kernel):
    """Matérn-5/2, Matérn-3/2 or RBF with BoTorch's dimension-scaled lengthscale prior and
    no outputscale, on D squared feature differences features(x1, x2) in place of
    (x1 - x2)^2."""

    has_lengthscale = True

    def __init__(
        self, features: Features, n_features: int, family: Family = "matern52"
    ):
        prior = LogNormalPrior(
            loc=math.sqrt(2) + 0.5 * math.log(n_features), scale=math.sqrt(3)
        )
        super().__init__(
            ard_num_dims=n_features,
            lengthscale_prior=prior,
            lengthscale_constraint=GreaterThan(
                2.5e-2, transform=None, initial_value=prior.mode
            ),
        )
        self.ard_num_dims = (
            None  # the D lengthscales act on features, not on the inputs' columns
        )
        self.features = features
        self.family = family
        self.cache: tuple[Tensor, Tensor, Tensor] | None = None

    def squared_differences(self, x1: Tensor, x2: Tensor) -> Tensor:
        """features(x1, x2), cached for repeated constant inputs (the training data while fitting)."""
        if x1.requires_grad or x2.requires_grad:
            return self.features(x1, x2)
        if self.cache is not None:
            c1, c2, F = self.cache
            if (
                c1.shape == x1.shape
                and c2.shape == x2.shape
                and torch.equal(c1, x1)
                and torch.equal(c2, x2)
            ):
                return F
        F = self.features(x1, x2)
        self.cache = (x1, x2, F)
        return F

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, **params) -> Tensor:
        if diag and x1.shape == x2.shape and torch.equal(x1, x2):
            return torch.ones(x1.shape[:-1], dtype=x1.dtype)
        F = self.squared_differences(x1, x2)
        r2 = torch.sum(F / self.lengthscale.unsqueeze(-2) ** 2, dim=-1)
        if self.family == "rbf":
            K = torch.exp(-0.5 * r2)
        elif self.family == "matern32":
            r = math.sqrt(3) * torch.sqrt(r2.clamp_min(1e-30))
            K = (1 + r) * torch.exp(-r)
        else:
            r = math.sqrt(5) * torch.sqrt(r2.clamp_min(1e-30))
            K = (1 + r + r**2 / 3) * torch.exp(-r)
        return torch.diagonal(K, dim1=-2, dim2=-1) if diag else K


class Hyper(NamedTuple):
    """Fitted GP hyperparameters, on standardized outputs."""

    ls: np.ndarray  # lengthscale per feature
    mean: float
    noise: float


def fit(
    U: Float[Tensor, "n p"],
    y: Float[Tensor, "n"],
    features: Features | None = None,
    n_features: int | None = None,
    family: Family = "matern52",
) -> SingleTaskGP:
    """SingleTaskGP of -y (BoTorch maximizes) on the finite observations, the family's ARD
    kernel on U or DistanceKernel(features, n_features, family), fit by fit_gpytorch_mll."""
    assert family in get_args(Family), family
    finite = torch.isfinite(y)
    if features is None:
        covar_module = get_covar_module_with_dim_scaled_prior(
            U.shape[-1], use_rbf_kernel=family == "rbf"
        )
        # BoTorch's helper builds the Matérn at nu = 2.5 only
        if family == "matern32":
            covar_module.nu = 1.5
    else:
        covar_module = DistanceKernel(features, n_features, family)
    model = SingleTaskGP(U[finite], -y[finite, None], covar_module=covar_module)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def scaled_squared_distance(
    model: SingleTaskGP, u1: Float[Tensor, "n1 p"], u2: Float[Tensor, "n2 p"]
) -> Float[Tensor, "n1 n2"]:
    """r^2 = sum_j F_j / ls_j^2, the squared distance the fitted kernel is a function of."""
    kernel = model.covar_module
    ls = kernel.lengthscale.detach().reshape(-1)
    if isinstance(kernel, DistanceKernel):
        F = kernel.features(u1, u2)
    else:
        F = (u1.unsqueeze(-2) - u2.unsqueeze(-3)) ** 2
    return torch.sum(F / ls**2, dim=-1)


def pullback_metric(
    model: SingleTaskGP, u0: Float[Tensor, "p"], chunk: int = 256
) -> Float[Tensor, "p p"]:
    """G with r^2(u0 + du, u0) = du^T G du + O(du^3): the kernel's distance pulled back to the
    unit cube, half the Hessian of r^2(., u0) at u0, by batched double backward."""
    u0 = u0.detach()
    u = u0.clone().requires_grad_(True)
    # eager: compiled backward graphs do not support double backward
    with torch.compiler.set_stance("force_eager"):
        r2 = scaled_squared_distance(model, u[None], u0[None]).sum()
        (grad,) = torch.autograd.grad(r2, u, create_graph=True)
        basis = torch.eye(len(u0), dtype=u0.dtype)
        rows = [
            torch.autograd.grad(grad, u, v, retain_graph=True, is_grads_batched=True)[0]
            for v in basis.split(chunk)
        ]
    G = 0.5 * torch.cat(rows)
    return 0.5 * (G + G.T)


def hyper(model: SingleTaskGP) -> Hyper:
    return Hyper(
        model.covar_module.lengthscale.detach().reshape(-1).numpy(),
        float(model.mean_module.constant),
        float(model.likelihood.noise),
    )
