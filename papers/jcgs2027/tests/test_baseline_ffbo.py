import numpy as np
import pytest
import torch

from benchmark import BudgetExhausted, Oracle
from benchmark.methods import METHODS
from tests.ridge import RIDGES


@pytest.mark.parametrize("target", ["gramacylee_ridge", "ackley_ridge"])
def test_ffbo_spends_the_budget(target):
    oracle = Oracle(RIDGES[target](), budget=12, n_init=4)
    with pytest.raises(BudgetExhausted):
        METHODS["ffbo"](0, oracle, n_quad=256, n_restarts=1)
    assert oracle.n == oracle.budget
    assert np.all(np.isfinite(oracle.ys))
    # the candidates evaluate to finite values of the right shape
    y = oracle.candidates[-1](torch.zeros(oracle.d))
    assert y.shape == (oracle.k,) and bool(torch.isfinite(y).all())


def test_frechet_gradient_matches_finite_differences():
    from alga import rkhs
    from benchmark.methods.baselines.ffbo import ffgp

    generator = torch.Generator().manual_seed(0)
    k, M, n, d = 2, 5, 6, 2
    atoms = rkhs.RBFMixture.sample(
        (k, M, d), (-1.0, 1.0), (1e-3, 2.0), (-3.0, 3.0), generator=generator
    )
    xq = 2 * torch.rand(128, d, generator=generator) - 1
    R = ffgp.l2_root(atoms, xq)
    Thetas = torch.randn(n, k, M + 1, generator=generator)
    y = torch.randn(n, generator=generator)
    params = torch.log(torch.tensor([1.0, 1e-2, 0.7, 1.3]))
    ucb_D = ffgp.UCB(params, ffgp.Dobs(R, Thetas), y, 0.5)
    Zobs = ffgp.embed(R, Thetas)

    theta = torch.randn(k, M + 1, generator=generator)
    D = ffgp.sq_dist(ffgp.embed(R, theta), Zobs).requires_grad_(True)
    (G,) = torch.autograd.grad(ucb_D(D), D)
    grad = 2.0 * torch.einsum("ij,ija->ja", G, theta - Thetas)
    h = torch.randn(theta.shape, generator=generator)
    P = torch.einsum("jba,jbc->jac", R, R)  # L2 Gram matrix: <grad, h>_L2 = grad^T P h

    def ucb(th):
        return ucb_D(ffgp.sq_dist(ffgp.embed(R, th), Zobs))

    eps = 1e-6
    with torch.no_grad():
        fd = (ucb(theta + eps * h) - ucb(theta - eps * h)) / (2 * eps)
        expected = torch.einsum("ja,jab,jb->", grad, P, h)
    assert torch.allclose(fd, expected, rtol=1e-5, atol=1e-8)
