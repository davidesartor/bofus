import math

import pytest
import torch
from gpytorch.kernels import MaternKernel, RBFKernel
from torch.testing import assert_close

from alga import gp

STOCK = {
    "matern52": lambda: MaternKernel(nu=2.5, ard_num_dims=3),
    "matern32": lambda: MaternKernel(nu=1.5, ard_num_dims=3),
    "rbf": lambda: RBFKernel(ard_num_dims=3),
}


def bowl(n, p=3, seed=0):
    U = torch.rand(n, p, generator=torch.Generator().manual_seed(seed))
    return U, torch.sin(3 * U).sum(-1)


def squared_differences(u1, u2):
    return (u1.unsqueeze(-2) - u2.unsqueeze(-3)) ** 2


@pytest.mark.parametrize("family", STOCK)
def test_distance_kernel_on_squared_differences_is_the_stock_kernel(family):
    U, y = bowl(7)
    stock = STOCK[family]()
    ours = gp.DistanceKernel(squared_differences, 3, family)
    ls = torch.tensor([[0.3, 0.7, 1.4]])
    stock.lengthscale = ours.lengthscale = ls
    V = bowl(4, seed=1)[0]
    with torch.no_grad():
        assert_close(ours(U, V).to_dense(), stock(U, V).to_dense())
        assert_close(ours(U, diag=True), stock(U, diag=True))
        # a second call hits the cache and agrees
        assert_close(ours(U, V).to_dense(), stock(U, V).to_dense())


@pytest.mark.parametrize("family", STOCK)
def test_fit_drops_nan_and_respects_the_bounds(family):
    U, y = bowl(10)
    y[[2, 5]] = torch.nan
    for features, n_features in ((None, None), (squared_differences, 3)):
        model = gp.fit(U, y, features, n_features, family)
        assert model.train_inputs[0].shape == (8, 3)
        h = gp.hyper(model)
        assert h.ls.shape == (3,) and (h.ls >= 2.5e-2).all()
        assert h.noise >= 1e-4 and math.isfinite(h.mean)
        kernel, stock = model.covar_module, STOCK[family]()
        if features is None:
            assert type(kernel) is type(stock)
            assert getattr(kernel, "nu", None) == getattr(stock, "nu", None)
        else:
            assert kernel.family == family


def test_fit_handles_duplicated_observations():
    U, y = bowl(6)
    U, y = torch.cat([U, U[:1].expand(4, 3)]), torch.cat([y, y[:1].expand(4)])
    h = gp.hyper(gp.fit(U, y, squared_differences, 3))
    assert torch.isfinite(torch.as_tensor(h.ls)).all()
    assert math.isfinite(h.noise) and h.noise >= 1e-4


def test_pullback_metric_is_the_kernel_metric_pulled_back():
    U, y = bowl(10)
    U, y = U.double(), y.double()
    ls = torch.tensor([0.3, 0.7, 1.4], dtype=torch.float64)
    u0 = torch.tensor([0.2, 0.5, 0.9], dtype=torch.float64)

    def sine_differences(u1, u2):
        return (torch.sin(3 * u1).unsqueeze(-2) - torch.sin(3 * u2).unsqueeze(-3)) ** 2

    for features, jacobian in (
        (None, torch.ones(3, dtype=torch.float64)),
        (squared_differences, torch.ones(3, dtype=torch.float64)),
        (sine_differences, 3 * torch.cos(3 * u0)),
    ):
        model = gp.fit(U, y, features, None if features is None else 3)
        model.covar_module.lengthscale = ls
        assert_close(gp.pullback_metric(model, u0), torch.diag(jacobian**2 / ls**2))
