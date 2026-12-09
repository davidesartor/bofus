import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
import pytest

from bofus import gp, rkhs
from bofus.acquisition import (
    log_expected_improvement,
    log_student_t_expected_improvement,
    optimize_expected_improvement,
    prune_atoms,
    propose_atoms,
    q_log_expected_improvement,
    upper_confidence_bound,
)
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


@pytest.mark.parametrize("sigma", [1.0, 1e-3], ids=lambda s: f"sigma={s:g}")
def test_single_point_q_log_ei_matches_analytic(sigma):
    """The relu temperature sits far below the posterior scale, so small improvements stay EI."""
    mu, y_best = jnp.array([0.5 * sigma]), jnp.array(0.0)
    eps = jr.normal(jr.key(0), (50_000, 1))
    got = q_log_expected_improvement(mu, jnp.array([[sigma**2]]), y_best, eps)
    expected = log_expected_improvement(mu[0], jnp.array(sigma), y_best)
    assert got == pytest.approx(expected, abs=5e-2)


def test_ucb_matches_formula_and_broadcasts():
    mu = jnp.linspace(-1.0, 1.0, 5)
    sigma = jnp.ones((3, 5))
    out = upper_confidence_bound(mu, sigma, jnp.array(4.0))
    assert out.shape == (3, 5)
    assert out == pytest.approx(-mu + 2.0 * sigma)


def test_matches_vmap_over_scalars():
    mu = jnp.linspace(-5.0, 5.0, 11)
    sigma, y_best = jnp.array(0.3), jnp.array(1.0)
    batched = log_expected_improvement(mu, sigma, y_best)
    vmapped = jax.vmap(lambda m: log_expected_improvement(m, sigma, y_best))(mu)
    assert batched == pytest.approx(vmapped)


# ---- optimization over amplitudes on a pool ----

L_RANGE = (jnp.array(0.05**2), jnp.array(0.4**2))
A_RANGE = (jnp.array(-3.0), jnp.array(3.0))
BOX = (-1.0, 1.0)


def make_surrogate(n=8, k=2, p=8, n_active=6, d=2, seed=0, **kw):
    """A GP on a pool whose last atoms are still inactive."""
    key_atoms, key_a, key_y, key_fit = jr.split(jr.key(seed), 4)
    atoms = RBFMixture.sample(key_atoms, (p, d), L_RANGE, (1.0, 1.0), BOX)
    active = jnp.arange(p) < n_active
    A = jr.normal(key_a, (n, k, p)) * active
    ys = jr.normal(key_y, (n,))
    l0 = jnp.full(d, L_RANGE[0])
    surrogate = gp.GaussianProcess.fit(
        key_fit, atoms, active, A, ys, x_range=BOX, l0=l0, **kw
    )
    return active, surrogate


@pytest.mark.parametrize("batch_size", [1, 2])
def test_optimize_returns_valid_candidate(batch_size):
    active, surrogate = make_surrogate()
    best = optimize_expected_improvement(
        jr.key(3), surrogate, active, A_RANGE, m=2, batch_size=batch_size, n_probes=64
    )
    assert best.shape == (batch_size, *surrogate.A.shape[1:])
    assert bool(jnp.isfinite(surrogate.predict_joint(best)[0]).all())

    # the refined candidate stays inside the box and off the inactive atoms
    assert bool(((best >= A_RANGE[0]) & (best <= A_RANGE[1])).all())
    assert bool((best[..., ~active] == 0.0).all())


def test_optimize_with_periodic_inputs_and_fitted_weight():
    active, surrogate = make_surrogate(periodic=(True, False), n_atoms=4)
    best = optimize_expected_improvement(
        jr.key(2), surrogate, active, A_RANGE, m=2, n_probes=64
    )
    assert bool(jnp.isfinite(surrogate.predict_joint(best)[0]).all())


def test_prune_drops_the_cheapest_atoms_within_budget():
    # acquisition lost per atom is its weight: a gain of 10 at rho 0.25 drops the 0.5 and 1 atoms
    weight = jnp.array([0.5, 4.0, 1.0, 3.0, 0.0])
    alpha = jnp.array([[[1.0, 1.0, 1.0, 1.0, 0.0]]])
    acquisition = lambda a: jnp.sum(weight * (a[0, 0] != 0)) + 10.0
    pruned = prune_atoms(acquisition, alpha, baseline=jnp.array(8.5), rho=0.25)
    assert pruned[0, 0].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0]


def test_prune_keeps_everything_without_gain_over_the_baseline():
    alpha = jnp.ones((1, 1, 3))
    acquisition = lambda a: jnp.sum(a)
    pruned = prune_atoms(acquisition, alpha, baseline=jnp.array(5.0), rho=1.0)
    assert bool((pruned == alpha).all())


@pytest.mark.parametrize("batch_size", [1, 2])
def test_optimize_with_pruning_returns_a_sparser_valid_candidate(batch_size):
    active, surrogate = make_surrogate()
    kw = dict(m=2, batch_size=batch_size, n_probes=64)
    dense = optimize_expected_improvement(jr.key(3), surrogate, active, A_RANGE, **kw)
    sparse = optimize_expected_improvement(
        jr.key(3), surrogate, active, A_RANGE, prune_rho=0.5, **kw
    )
    assert bool(jnp.isfinite(surrogate.predict_joint(sparse)[0]).all())
    assert bool(((sparse == dense) | (sparse == 0.0)).all())
    assert int((sparse != 0).sum()) <= int((dense != 0).sum())


def test_proposed_atoms_come_from_the_prior_box():
    active, surrogate = make_surrogate(n_atoms=4)
    new = propose_atoms(jr.key(4), surrogate, active, L_RANGE, n_new=2, m=2)
    assert new.l.shape == new.x.shape == (2, 2)
    assert bool(((new.l >= L_RANGE[0]) & (new.l <= L_RANGE[1])).all())
    assert bool(((new.x >= BOX[0]) & (new.x <= BOX[1])).all())


def test_proposed_atoms_avoid_the_span_of_the_pool():
    """Candidates far from every active atom keep their norm, so they rank first."""
    active, surrogate = make_surrogate(n_atoms=1)
    new = propose_atoms(jr.key(4), surrogate, active, L_RANGE, n_new=2, m=2)
    atoms = jax.tree.map(lambda z: z[active], surrogate.atoms)
    overlap = rkhs.gram(new, atoms, surrogate.l0, BOX, rkhs.box_weight(BOX, 2))
    norm = lambda z: jnp.sqrt(
        jnp.diag(rkhs.gram(z, z, surrogate.l0, BOX, rkhs.box_weight(BOX, 2)))
    )
    cosine = overlap / norm(new)[:, None] / norm(atoms)[None, :]
    assert float(jnp.abs(cosine).max()) < 0.9


def test_student_t_ei_matches_quadrature():
    """Student-t log EI equals the integral of (y_best - y)+ against the t density, gradients finite."""
    dof, sigma, y_best = jnp.array(4.0), jnp.array(1.3), jnp.array(0.0)
    t = jnp.linspace(-1e3, 1e3, 2_000_001)
    for mu in [-2.0, 0.0, 1.5, 8.0, 40.0]:
        y = mu + sigma * t
        integrand = jnp.maximum(y_best - y, 0.0) * jsp.stats.t.pdf(t, dof)
        expected = jnp.log(jnp.trapezoid(integrand, t))
        got = log_student_t_expected_improvement(jnp.array(mu), sigma, y_best, dof)
        assert got == pytest.approx(expected, abs=1e-3)
        grad = jax.grad(log_student_t_expected_improvement)(
            jnp.array(mu), sigma, y_best, dof
        )
        assert bool(jnp.isfinite(grad))


def test_student_t_ei_tends_to_gaussian():
    mu = jnp.linspace(-3.0, 1.2, 25)
    sigma, y_best = jnp.array(0.7), jnp.array(0.5)
    t_ei = log_student_t_expected_improvement(mu, sigma, y_best, jnp.array(1e3))
    assert t_ei == pytest.approx(
        log_expected_improvement(mu, sigma, y_best), rel=1e-2, abs=1e-2
    )
