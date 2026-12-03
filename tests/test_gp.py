import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from bofus import gp, rkhs

D, P, K = 1, 6, 1
L_RANGE = (jnp.array(0.2**2), jnp.array(1.0))
BOX = (-1.0, 1.0)


def make_pool(n: int, p: int = P, d: int = D, k: int = K, seed: int = 0):
    """A pool of p atoms, n amplitude vectors on it and their observations."""
    rng = np.random.default_rng(seed)
    atoms = rkhs.RBFMixture(
        l=jnp.full((p, d), 0.2**2), x=jnp.asarray(rng.random((p, d))), a=jnp.ones(p)
    )
    A = jnp.asarray(rng.uniform(-1, 1, (n, k, p)))
    ys = jnp.asarray(rng.standard_normal(n))
    return atoms, A, ys


def box(d: int):
    """The box weight in d dimensions."""
    return rkhs.box_weight(BOX, d)


def fit(atoms, A, ys, active=None, **kw):
    p, d = atoms.x.shape
    active = jnp.ones(p, bool) if active is None else active
    kw = dict(x_range=BOX, l0=jnp.full(d, L_RANGE[0])) | kw
    return gp.GaussianProcess.fit(jr.key(0), atoms, active, A, ys, **kw)


def pad_observations(A, *ys, pad: int):
    """Append pad copies of the first amplitude vector, their observations nan."""
    A = jnp.concatenate([A, jnp.broadcast_to(A[:1], (pad, *A.shape[1:]))])
    return A, *(jnp.concatenate([y, jnp.full(pad, jnp.nan)]) for y in ys)


def test_predict_is_scalar_output():
    atoms, A, ys = make_pool(8)
    fitted = fit(atoms, A, ys)
    mean, cov = fitted.predict_joint(A)
    assert mean.shape == (8,)
    assert cov.shape == (8, 8)
    mean, var = fitted.predict_marginal(A)
    assert mean.shape == var.shape == (8,)


def test_posterior_interpolates_observations():
    """With a tiny nugget the posterior mean must pass near the observed values."""
    atoms, A, ys = make_pool(8, seed=1)
    fitted = fit(atoms, A, ys, nugget_range=jnp.array([1e-6, 1e-4]))
    mean, cov = fitted.predict_joint(A)
    np.testing.assert_allclose(mean, ys, atol=1e-2)
    assert bool((jnp.diag(cov) >= -1e-8).all())


def test_l2_posterior_interpolates_observations():
    """Without an ambient lengthscale the GP compares functions in L2 on the line."""
    atoms, A, ys = make_pool(8, seed=1)
    fitted = fit(atoms, A, ys, l0=None, nugget_range=jnp.array([1e-6, 1e-4]))
    mean, cov = fitted.predict_joint(A)
    assert fitted.l0 is None
    np.testing.assert_allclose(mean, ys, atol=1e-2)
    assert bool((jnp.diag(cov) >= -1e-8).all())


def test_pool_distance_matches_the_mixture_distance():
    """Distances through the pool Gram equal those of the mixtures the amplitudes stand for."""
    atoms, A, _ = make_pool(5, d=2, k=2, seed=1)
    l0 = jnp.full(2, L_RANGE[0])
    G = rkhs.gram(atoms, atoms, l0, BOX, box(2))
    fs = rkhs.mixture(atoms, A)
    rows, cols = (jax.tree.map(lambda z: z[i], fs) for i in (jnp.s_[:, None], None))
    expected = rkhs.squared_distance(rows, cols, l0, BOX, box(2))
    np.testing.assert_allclose(
        gp.pairwise_squared_distance(G, A), expected, rtol=1e-6, atol=1e-9
    )


def test_single_atom_fit_uses_the_box_weight():
    """n_atoms=1 fits one amplitude per output on the box weight."""
    atoms, A, ys = make_pool(8, d=2, k=2, seed=1)
    rho = fit(atoms, A, ys).rho
    np.testing.assert_allclose(rho.l, jnp.broadcast_to(box(2).l, (2, 1, 2)))
    np.testing.assert_allclose(rho.x, jnp.broadcast_to(box(2).x, (2, 1, 2)))


def test_fitted_rho_basis_interpolates():
    """A many-atom basis, shared across outputs with amplitudes per output, still interpolates."""
    atoms, A, ys = make_pool(8, d=2, k=2, seed=1)
    fitted = fit(atoms, A, ys, n_atoms=16, nugget_range=jnp.array([1e-6, 1e-4]))
    rho = fitted.rho
    assert rho.l.shape == rho.x.shape == (2, 16, 2)
    np.testing.assert_array_equal(rho.l[0], rho.l[1])
    assert not np.allclose(rho.a[0], rho.a[1])

    # every atom past the box weight sits on a pool atom
    offsets = jnp.abs(rho.x[0, 1:, None] - atoms.x[None]).sum(-1)
    assert float(offsets.min(-1).max()) == 0.0

    mean, _ = fitted.predict_joint(A)
    np.testing.assert_allclose(mean, ys, atol=1e-2)


def test_cached_gram_is_the_gram_under_the_fitted_weight():
    atoms, A, ys = make_pool(8, d=2, k=2, seed=1)
    fitted = fit(atoms, A, ys, n_atoms=4)
    for o in range(2):
        weight = jax.tree.map(lambda z: z[o], fitted.rho)
        G = rkhs.gram(atoms, atoms, fitted.l0, BOX, weight)
        np.testing.assert_allclose(fitted.G[o], G, rtol=1e-6, atol=1e-9)


def test_per_dimension_ambient_lengthscale():
    """An uneven per-dimension l0 changes the geometry and still fits."""
    atoms, A, ys = make_pool(8, d=2, seed=1)
    constant_l0 = jnp.full(2, L_RANGE[0])
    uneven_l0 = L_RANGE[0] * jnp.array([1.0, 0.5])
    constant = rkhs.gram(atoms, atoms, constant_l0, BOX, box(2))
    uneven = rkhs.gram(atoms, atoms, uneven_l0, BOX, box(2))
    assert not np.allclose(uneven, constant, rtol=1e-3)

    fitted = fit(atoms, A, ys, l0=uneven_l0, nugget_range=jnp.array([1e-6, 1e-4]))
    mean, _ = fitted.predict_joint(A)
    assert fitted.l0.shape == (2,)
    np.testing.assert_allclose(mean, ys, atol=1e-2)


def test_padded_observations_are_inert():
    """NaN-marked padded entries must not change the likelihood or the posterior."""
    atoms, A, ys = make_pool(6, seed=2)
    padded_A, padded_ys = pad_observations(A, ys, pad=4)

    fitted = fit(atoms, A, ys)

    def loglik(G, A, y):
        d2 = gp.pairwise_squared_distance(G, A)
        K = fitted.profile(gp.utils.safe_sqrt(d2.sum(-1)))
        return gp.loglikelihood(K + fitted.g * jnp.eye(len(y)), y)

    value_and_grad = jax.value_and_grad(loglik)
    value, grad = value_and_grad(fitted.G[0], A, ys)
    padded_value, padded_grad = value_and_grad(fitted.G[0], padded_A, padded_ys)
    np.testing.assert_allclose(value, padded_value, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(grad, padded_grad, rtol=1e-3, atol=1e-5)

    # same key, so both fits run from the same starts
    padded = fit(atoms, padded_A, padded_ys)
    mean, cov = fitted.predict_joint(A)
    padded_mean, padded_cov = padded.predict_joint(A)
    np.testing.assert_allclose(mean, padded_mean, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(cov, padded_cov, rtol=1e-4, atol=1e-5)


def test_inactive_pool_atoms_are_inert():
    """Padded pool atoms carry zero amplitude, so the fit and the posterior ignore them."""
    atoms, A, ys = make_pool(6, seed=2)
    pad = 2
    padded_atoms = jax.tree.map(
        lambda z: jnp.concatenate([z, jnp.broadcast_to(z[:1], (pad, *z.shape[1:]))]),
        atoms,
    )
    padded_A = jnp.pad(A, ((0, 0), (0, 0), (0, pad)))
    active = jnp.arange(P + pad) < P

    fitted = fit(atoms, A, ys)
    padded = fit(padded_atoms, padded_A, ys, active=active)
    np.testing.assert_allclose(padded.rho.a, fitted.rho.a, rtol=1e-6)
    for a, b in zip(fitted.predict_joint(A), padded.predict_joint(padded_A)):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)


def test_fit_stays_finite_on_duplicated_observations():
    """A design with repeated functions makes the covariance rank-deficient; fit/predict must not turn to NaN."""
    rng = np.random.default_rng(2)
    n, distinct = 24, 3
    atoms, unique_A, _ = make_pool(distinct, seed=2)
    A = unique_A[jnp.asarray(rng.integers(0, distinct, n))]
    ys = jnp.asarray(rng.standard_normal(n))

    fitted = fit(atoms, A, ys)
    mean, cov = fitted.predict_joint(A)
    assert bool(jnp.isfinite(mean).all())
    assert bool(jnp.isfinite(cov).all())


def test_trend_and_scale_match_gls_formulas():
    """b and nu must equal the closed-form GLS / REML estimates on a dense covariance."""
    rng = np.random.default_rng(3)
    n = 8
    A = rng.standard_normal((n, n))
    K = jnp.asarray(A @ A.T + n * np.eye(n))
    y = jnp.asarray(rng.standard_normal(n))

    _, _, _, b, nu, dof = gp.factorize(K, y)
    assert float(dof) == n - 1

    Ki = np.linalg.inv(K)
    b_naive = np.sum(Ki @ np.asarray(y)) / np.sum(Ki)
    r = np.asarray(y) - b_naive
    nu_naive = r @ Ki @ r / (n - 1)
    np.testing.assert_allclose(float(b), b_naive, rtol=1e-4)
    np.testing.assert_allclose(float(nu), nu_naive, rtol=1e-4)


def test_loglikelihood_matches_naive_reml_formula():
    rng = np.random.default_rng(4)
    n = 8
    A = rng.standard_normal((n, n))
    K = jnp.asarray(A @ A.T + n * np.eye(n))
    y = jnp.asarray(rng.standard_normal(n))

    got = gp.loglikelihood(K, y)

    Ki = np.linalg.inv(K)
    b = np.sum(Ki @ np.asarray(y)) / np.sum(Ki)
    r = np.asarray(y) - b
    nu = r @ Ki @ r / (n - 1)
    logdet = np.linalg.slogdet(np.asarray(K))[1] + np.log(np.sum(Ki))
    naive = -0.5 * ((n - 1) * np.log(nu) + logdet)
    np.testing.assert_allclose(float(got), naive, rtol=1e-4)


def test_fitted_rho_downweights_uninformative_output():
    """y depends on output 0 only, so its fitted weight must dominate the noise output's."""
    atoms, A, _ = make_pool(24, k=2, seed=5)
    ys = rkhs.mixture(atoms, A)(jnp.full(D, 0.5), BOX)[:, 0]

    rho = fit(atoms, A, ys).rho.a.sum(-1)
    assert float(rho[0]) > 2.0 * float(rho[1])


def test_negligible_y_std_matches_noiseless_fit():
    """Measurement stds far below the nugget leave the fit as without them."""
    atoms, A, ys = make_pool(8, seed=4)
    noiseless = fit(atoms, A, ys)
    noisy = fit(atoms, A, ys, y_std=jnp.full(8, 1e-6))
    np.testing.assert_allclose(noisy.nu, noiseless.nu, rtol=1e-2)
    for a, b in zip(noisy.predict_joint(A), noiseless.predict_joint(A)):
        np.testing.assert_allclose(a, b, rtol=1e-2, atol=1e-4)


def test_y_std_relaxes_interpolation():
    """A noisy observation pulls the posterior less than an exact one."""
    atoms, A, ys = make_pool(8, seed=5)
    y_std = jnp.zeros(8).at[0].set(3.0)
    mean, var = fit(atoms, A, ys, y_std=y_std).predict_marginal(A)
    exact_mean, exact_var = fit(atoms, A, ys).predict_marginal(A)
    assert abs(mean[0] - ys[0]) > abs(exact_mean[0] - ys[0])
    assert var[0] > exact_var[0]


def test_padded_y_std_is_inert():
    """NaN y_std on padded entries changes nothing."""
    atoms, A, ys = make_pool(6, seed=6)
    y_std = jnp.linspace(0.1, 0.5, 6)
    padded_A, padded_ys, padded_std = pad_observations(A, ys, y_std, pad=3)

    fitted = fit(atoms, A, ys, y_std=y_std)
    padded = fit(atoms, padded_A, padded_ys, y_std=padded_std)
    assert jnp.isfinite(padded.nu)
    for a, b in zip(fitted.predict_joint(A), padded.predict_joint(A)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5)


def test_dof_is_reml_and_gaussian_with_known_noise():
    atoms, A, ys = make_pool(7, seed=7)
    assert float(fit(atoms, A, ys).dof) == 6.0
    assert fit(atoms, A, ys, y_std=jnp.full(7, 0.1)).dof is None
