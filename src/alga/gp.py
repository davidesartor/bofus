"""BoTorch's default GP, SingleTaskGP fit by fit_gpytorch_mll, optionally on feature distances."""

import math
from typing import Callable, NamedTuple

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import RBFKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import LogNormalPrior
from jaxtyping import Float
from torch import Tensor

# squared feature differences between two batches of unit-cube points
Features = Callable[
    [Float[Tensor, "... n1 p"], Float[Tensor, "... n2 p"]], Float[Tensor, "... n1 n2 D"]
]


class DistanceRBFKernel(RBFKernel):
    """BoTorch's default kernel (RBF, dimension-scaled lengthscale prior, no outputscale) on
    D squared feature differences features(x1, x2) in place of (x1 - x2)^2."""

    def __init__(self, features: Features, n_features: int):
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
        K = torch.exp(-0.5 * torch.sum(F / self.lengthscale.unsqueeze(-2) ** 2, dim=-1))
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
) -> SingleTaskGP:
    """SingleTaskGP of -y (BoTorch maximizes) on the finite observations, stock ARD kernel on U
    or DistanceRBFKernel(features, n_features), fit by fit_gpytorch_mll."""
    finite = torch.isfinite(y)
    covar_module = None if features is None else DistanceRBFKernel(features, n_features)
    model = SingleTaskGP(U[finite], -y[finite, None], covar_module=covar_module)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    return model


def hyper(model: SingleTaskGP) -> Hyper:
    return Hyper(
        model.covar_module.lengthscale.detach().reshape(-1).numpy(),
        float(model.mean_module.constant),
        float(model.likelihood.noise),
    )
