# TENTATIVE: copied from jcgs2027; needs benchmark.targets.Projection (not on this branch) to run

import jax
import jax.numpy as jnp
import pytest

import bofus.adaptive_bo.optimize as bofus
from benchmark.targets import Projection
from vlse import GramacyLee


@pytest.fixture(scope="module")
def target():
    return Projection(GramacyLee(normalized=True))


def test_minimize_spends_the_budget_and_returns_the_best(target):
    calls = []
    result = bofus.minimize(
        target, target.d, target.k, budget=10, n_init=4, m=2, seed=0,
        callback=lambda n, f, y: calls.append(n),
    )
    assert result.y.shape == (10,) and jnp.all(jnp.isfinite(result.y))
    assert result.f.a.shape[0] == 10
    assert float(result.best_y) == float(jnp.min(result.y))
    assert calls == list(range(1, 11))


def test_minimize_is_deterministic_in_the_seed(target):
    run = lambda: bofus.minimize(target, target.d, target.k, budget=6, n_init=4, m=2, seed=3)
    assert jnp.array_equal(run().y, run().y)


def test_fixed_l_shares_one_lengthscale(target):
    result = bofus.minimize(target, target.d, target.k, budget=6, n_init=4, m=2, fixed_l=0.04)
    assert jnp.allclose(result.f.l, 0.04)


def test_minimize_accepts_a_user_objective_on_another_box():
    # a user objective: squared distance to sin on [0, 2 pi], checked on a grid
    xs = jnp.linspace(0.0, 2 * jnp.pi, 64)[:, None]

    def objective(u, **kw):
        values = jax.vmap(lambda x: u(x, **kw)[0])(xs)
        return jnp.mean(jnp.square(values - jnp.sin(xs[:, 0])))

    result = bofus.minimize(objective, 1, 1, budget=8, n_init=4, m=2, x_range=(0.0, 2 * jnp.pi))
    assert jnp.isfinite(result.best_y)
