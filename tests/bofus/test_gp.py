import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from bofus import gp, rkhs


def bowl(n, D=3, seed=0):
    X = jr.uniform(jr.key(seed), (n, D))
    y = jnp.sin(3 * X).sum(-1)
    F = jnp.square(X[:, None, :] - X[None, :, :])
    return X, F, gp.standardize(y)[0]


def pad(F, y, size):
    """Pad as bofus.minimize does: copies of the first point, nan values."""
    n = len(y)
    idx = jnp.concatenate([jnp.arange(n), jnp.zeros(size - n, int)])
    return F[idx][:, idx], jnp.concatenate([y, jnp.full(size - n, jnp.nan)])


def test_standardize_ignores_padding_and_handles_constants():
    y = jnp.array([1.0, 2.0, 4.0])
    padded = jnp.concatenate([y, jnp.full(5, jnp.nan)])
    assert gp.standardize(padded)[0][:3] == pytest.approx(gp.standardize(y)[0])
    z, mu, sd = gp.standardize(jnp.full(4, 3.0))
    assert float(sd) == 1.0 and bool(jnp.all(z == 0.0))


def test_padded_observations_are_inert():
    X, F, y = bowl(6)
    h = gp.Hyper(jnp.array([0.3, 0.7, 1.4]), jnp.asarray(0.1), jnp.asarray(0.02))
    Fp, yp = pad(F, y, 16)
    assert float(gp.neg_log_posterior(h, Fp, yp)) == pytest.approx(float(gp.neg_log_posterior(h, F, y)), rel=1e-10)

    xq = jr.uniform(jr.key(1), (3,))
    Fq = jnp.square(X - xq)[:, None, :]
    Fqp = jnp.concatenate([Fq, jnp.broadcast_to(Fq[0], (10, 1, 3))])
    expected = [float(v) for v in gp.Posterior.condition(h, F, y).predict(Fq)]
    actual = [float(v) for v in gp.Posterior.condition(h, Fp, yp).predict(Fqp)]
    assert actual == pytest.approx(expected, rel=1e-8)


def test_posterior_interpolates_observations_with_small_noise():
    X, F, y = bowl(8)
    h = gp.Hyper(jnp.full(3, 0.5), jnp.asarray(0.0), jnp.asarray(1e-8))
    post = gp.Posterior.condition(h, F, y)
    for i in range(len(y)):
        mean, var = post.predict(F[:, i : i + 1])
        assert float(mean) == pytest.approx(float(y[i]), abs=1e-4)
        assert float(var) < 1e-4


def test_fit_is_finite_and_respects_the_lower_bounds():
    _, F, y = bowl(10)
    # duplicated observations must not break the factorization
    F, y = pad(F, y, 16)
    y = y.at[10:].set(y[0])
    h = gp.fit(F, y)
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in jax.tree.leaves(h))
    assert bool(jnp.all(h.ls >= gp.LS_MIN)) and float(h.noise) >= gp.NOISE_MIN


def test_pairwise_squared_distance_is_symmetric_with_a_zero_diagonal():
    l_range = (jnp.array(0.01), jnp.array(1.0))
    f = rkhs.RBFMixture.sample(jr.key(0), (5, 2, 3, 2), l_range, (-3.0, 3.0), (-1.0, 1.0))
    for l0 in (jnp.full(2, 0.005), None):
        d2 = gp.pairwise_squared_distance(l0, (-1.0, 1.0), f)
        assert d2.shape == (5, 5, 2)
        assert bool(jnp.all(jnp.diagonal(d2, axis1=0, axis2=1) == 0.0))
        assert d2 == pytest.approx(jnp.swapaxes(d2, 0, 1), rel=1e-6, abs=1e-10)
        assert bool(jnp.all(d2 >= -1e-10))
