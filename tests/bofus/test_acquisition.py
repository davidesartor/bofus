import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
import pytest

from bofus.acquisition import boltzmann_select, log_expected_improvement, suggest
from bofus.rkhs import RBFMixture


def naive_log_ei(mu, sigma, y_best):
    z = (y_best - mu) / sigma
    return jnp.log(sigma * (jsp.stats.norm.pdf(z) + z * jsp.stats.norm.cdf(z)))


def test_matches_naive_in_easy_regime():
    mu = jnp.linspace(-2.0, 2.0, 20)
    sigma, y_best = jnp.array(0.7), jnp.array(0.5)
    got = log_expected_improvement(mu, sigma, y_best)
    assert got == pytest.approx(naive_log_ei(mu, sigma, y_best), abs=1e-5)


def test_finite_and_monotone_for_extreme_z():
    """Far below the incumbent log EI stays finite and decreasing, no -inf or NaN."""
    z = -jnp.logspace(0.0, 12.0, 30)
    log_ei = log_expected_improvement(-z, jnp.array(1.0), jnp.array(0.0))
    assert bool(jnp.isfinite(log_ei).all())
    assert bool((jnp.diff(log_ei) < 0).all())


@pytest.mark.parametrize("mu", [0.0, 5.0, 1e5, 1e10], ids=lambda m: f"mu={m:g}")
def test_grad_finite_in_every_branch(mu):
    grad = jax.grad(
        lambda m: log_expected_improvement(m, jnp.array(1.0), jnp.array(0.0))
    )(jnp.array(mu))
    assert bool(jnp.isfinite(grad))


def test_grad_wrt_sigma_finite():
    for mu in (0.0, 5.0, 1e5):
        grad = jax.grad(
            lambda s: log_expected_improvement(jnp.array(mu), s, jnp.array(0.0))
        )(jnp.array(1.0))
        assert bool(jnp.isfinite(grad))


def test_broadcasts_over_batch_shapes():
    mu = jnp.zeros((4, 3))
    sigma = jnp.ones(3)
    out = log_expected_improvement(mu, sigma, jnp.array(0.0))
    assert out.shape == (4, 3)
    assert out == pytest.approx(float(naive_log_ei(0.0, 1.0, 0.0)))


def test_boltzmann_select_is_distinct_and_keeps_the_argmax():
    values = jr.normal(jr.key(0), (64,)).at[5].set(jnp.nan).at[17].set(10.0)
    idx = boltzmann_select(jr.key(1), values, 10)
    assert len(set(idx.tolist())) == 10
    assert 17 in idx.tolist() and 5 not in idx.tolist()


def test_suggest_stays_in_the_box_and_beats_the_data():
    """On a smooth 2-d bowl the suggestion is inside the box and not an observed point."""
    lo, hi = jnp.array([-1.0, 0.0]), jnp.array([1.0, 2.0])
    Z = jr.uniform(jr.key(0), (8, 2), minval=lo, maxval=hi)
    y = jnp.sum(jnp.square(Z - jnp.array([0.2, 1.1])), axis=-1)
    y_std = (y - y.mean()) / y.std()
    # nan padding must be ignored
    Zp = jnp.concatenate([Z, jnp.broadcast_to(Z[0], (8, 2))])
    yp = jnp.concatenate([y_std, jnp.full(8, jnp.nan)])

    def features(z1, z2):
        u1, u2 = (z1 - lo) / (hi - lo), (z2 - lo) / (hi - lo)
        return jnp.square(u1[:, None, :] - u2[None, :, :])

    def draw(key, n):
        return jr.uniform(key, (n, 2), minval=lo, maxval=hi)

    z = suggest(jr.key(1), features, draw, lo, hi, Zp, yp, raw_samples=128, num_restarts=4)
    assert z.shape == (2,) and bool(jnp.all((z >= lo) & (z <= hi)))
    assert float(jnp.min(jnp.sum(jnp.square(Z - z), axis=-1))) > 1e-8


# ---- helpers shared with the benchmark tests ----

L_RANGE = (jnp.array(0.05**2), jnp.array(0.4**2))
A_RANGE = (jnp.array(-3.0), jnp.array(3.0))
BOX = (-1.0, 1.0)


def sample_functions(key, shape, l_range=L_RANGE):
    """Mixtures from the prior."""
    return RBFMixture.sample(key, shape, BOX, l_range, A_RANGE)
