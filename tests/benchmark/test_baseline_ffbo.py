import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from benchmark import X_RANGE, BudgetExhausted, Oracle
from benchmark.methods import METHODS
from benchmark.targets import TARGETS


@pytest.mark.parametrize("target", ["gramacylee_ridge", "ackley_ridge"])
def test_ffbo_spends_the_budget(target):
    oracle = Oracle(TARGETS[target](), budget=12, n_init=4)
    with pytest.raises(BudgetExhausted):
        METHODS["ffbo"](jr.key(0), oracle, n_quad=256, n_restarts=1)
    assert oracle.n == oracle.budget
    assert np.all(np.isfinite(oracle.ys))
    # the candidates evaluate under JAX to finite values of the right shape
    u = oracle.candidates[-1]
    y = u(jnp.zeros(oracle.d), x_range=X_RANGE, periodic=oracle.periodic)
    assert y.shape == (oracle.k,) and jnp.all(jnp.isfinite(y))


def test_frechet_gradient_matches_finite_differences():
    from benchmark.methods.ffbo import ffgp
    from bofus import rkhs

    key = jr.key(0)
    k, M, n, d = 2, 5, 6, 2
    atoms = rkhs.RBFMixture.sample(
        key, (k, M, d), (-1.0, 1.0), (1e-3, 2.0), (-3.0, 3.0)
    )
    xq = jr.uniform(jr.key(1), (128, d), minval=-1.0, maxval=1.0)
    R = ffgp.l2_root(atoms, xq, (-1.0, 1.0), None)
    Thetas = jr.normal(jr.key(2), (n, k, M + 1))
    y = jr.normal(jr.key(3), (n,))
    mask = jnp.arange(n) < n - 1  # one padded row
    params = jnp.log(jnp.array([1.0, 1e-2, 0.7, 1.3]))
    L = jnp.linalg.cholesky(ffgp._cov(params, ffgp._Dobs(R, Thetas), mask))
    alpha = jnp.linalg.solve(L @ L.T, jnp.where(mask, y, 0.0))
    Zobs = ffgp.embed(R, Thetas)

    def ucb_D(D):
        return ffgp._ucb_of_dist(D, params, L, alpha, mask, 0.5)

    theta = jr.normal(jr.key(4), (k, M + 1))
    G = jax.grad(ucb_D)(ffgp.sq_dist(ffgp.embed(R, theta), Zobs))
    grad = 2.0 * jnp.einsum("ij,ija->ja", G, theta[None] - Thetas)
    h = jr.normal(jr.key(5), theta.shape)
    P = jnp.einsum("jba,jbc->jac", R, R)  # L2 Gram matrix: <grad, h>_L2 = grad^T P h

    def ucb(th):
        return ucb_D(ffgp.sq_dist(ffgp.embed(R, th), Zobs))

    eps = 1e-6
    fd = (ucb(theta + eps * h) - ucb(theta - eps * h)) / (2 * eps)
    assert jnp.allclose(fd, jnp.einsum("ja,jab,jb->", grad, P, h), rtol=1e-5, atol=1e-8)
