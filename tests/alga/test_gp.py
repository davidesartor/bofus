import math

import torch
from botorch.models import SingleTaskGP
from torch.testing import assert_close

from alga import gp


def bowl(n, p=3, seed=0):
    U = torch.rand(n, p, generator=torch.Generator().manual_seed(seed))
    return U, torch.sin(3 * U).sum(-1)


def squared_differences(u1, u2):
    return (u1.unsqueeze(-2) - u2.unsqueeze(-3)) ** 2


def test_distance_kernel_on_squared_differences_is_the_stock_kernel():
    U, y = bowl(7)
    stock = SingleTaskGP(U, y[:, None]).covar_module
    ours = gp.DistanceRBFKernel(squared_differences, 3)
    ls = torch.tensor([[0.3, 0.7, 1.4]])
    stock.lengthscale = ours.lengthscale = ls
    V = bowl(4, seed=1)[0]
    with torch.no_grad():
        assert_close(ours(U, V).to_dense(), stock(U, V).to_dense())
        assert_close(ours(U, diag=True), stock(U, diag=True))
        # a second call hits the cache and agrees
        assert_close(ours(U, V).to_dense(), stock(U, V).to_dense())


def test_fit_drops_nan_and_respects_the_bounds():
    U, y = bowl(10)
    y[[2, 5]] = torch.nan
    for features, n_features in ((None, None), (squared_differences, 3)):
        model = gp.fit(U, y, features, n_features)
        assert model.train_inputs[0].shape == (8, 3)
        h = gp.hyper(model)
        assert h.ls.shape == (3,) and (h.ls >= 2.5e-2).all()
        assert h.noise >= 1e-4 and math.isfinite(h.mean)


def test_fit_handles_duplicated_observations():
    U, y = bowl(6)
    U, y = torch.cat([U, U[:1].expand(4, 3)]), torch.cat([y, y[:1].expand(4)])
    h = gp.hyper(gp.fit(U, y, squared_differences, 3))
    assert torch.isfinite(torch.as_tensor(h.ls)).all()
    assert math.isfinite(h.noise) and h.noise >= 1e-4
