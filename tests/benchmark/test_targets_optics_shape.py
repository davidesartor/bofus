import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from scipy import optimize, special

from test_acquisition import BOX, sample_functions
from benchmark.problem import TARGETS
from benchmark.targets.physics import Drum, GRINLens, HangingChain, SoapFilm
from benchmark.targets.physics.catenary import catenoid_area, catenoid_parameters
from benchmark.targets.physics.drum import J01, J11
from benchmark.targets.physics.lens import fisheye_index, luneburg_index, u_from_index

NAMES = [
    "lens_luneburg",
    "lens_fisheye",
    "drum_lambda1",
    "drum_lambda2",
    "chain_catenary",
    "soapfilm_catenoid",
    "soapfilm_goldschmidt",
]


@pytest.fixture(scope="module", params=NAMES)
def named_target(request):
    return request.param, TARGETS[request.param]()


def prior_draws(n, d, seed):
    """Draws as the harness makes them: 8 atoms, squared lengthscales in [1e-3, d]."""
    fs = sample_functions(jr.key(seed), (n, 1, 8, d), (jnp.asarray(1e-3), jnp.asarray(float(d))))
    return [jax.tree.map(lambda z: z[i], fs) for i in range(n)]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_finite_deterministic_and_above_optimum(named_target, seed):
    name, t = named_target
    assert (t.d, t.k) == (1, 1)
    kw = dict(x_range=BOX, periodic=getattr(t, "periodic", None))
    fs = prior_draws(6, t.d, seed)
    ys = np.array([float(t(f, **kw)) for f in fs])
    assert np.isfinite(ys).all(), (name, ys)
    assert float(t(fs[0], **kw)) == ys[0]
    if t.optimum is not None:
        assert (ys >= t.optimum).all(), (name, ys - t.optimum)
    else:
        assert (ys >= 2 * J01**2).all()  # lambda_2: Krahn-Szego bound over all domains


def test_registry_describes_the_targets():
    assert TARGETS["drum_lambda1"]().periodic == (True,)
    assert TARGETS["drum_lambda2"]().optimum is None
    assert TARGETS["soapfilm_goldschmidt"]().optimum == pytest.approx(2.0)


# gradient-index lenses


@pytest.mark.parametrize("source, index", [("plane", luneburg_index), ("rim", fisheye_index)])
def test_perfect_lenses_focus(source, index):
    assert float(GRINLens(source)(u_from_index(index))) == pytest.approx(0.0, abs=1e-4)


def test_uniform_index_misses_by_the_straight_ray_value():
    flat = lambda x, **_: jnp.full((1,), -60.0)  # n = 1 + 2 sigmoid(-60) (1 - r^2) ~ 1
    mid = (np.arange(64) + 0.5) / 64
    b, alpha = 2 * mid - 1, np.pi * (mid - 0.5)
    # straight chords: plane rays leave at (sqrt(1 - b^2), b), rim rays at angle 2 alpha
    plane = 10 * np.mean(2 - 2 * np.sqrt(1 - b**2))
    rim = 10 * np.mean(4 * np.sin(alpha) ** 2)
    assert float(GRINLens("plane")(flat)) == pytest.approx(plane, rel=1e-6)
    assert float(GRINLens("rim")(flat)) == pytest.approx(rim, rel=1e-6)


# Faber-Krahn drum


def polar_candidate(rho, gamma=0.5):
    """u with exp(gamma u(x)) = rho(theta), theta = pi (x + 1)."""
    return lambda x, **_: (jnp.log(rho(jnp.pi * (x[0] + 1))) / gamma)[None]


def test_disk_reaches_faber_krahn():
    disk = lambda x, **_: jnp.full((1,), 0.7)  # any radius: the area is normalised
    lam = Drum(1).eigenvalues(disk)
    assert float(lam[0]) == pytest.approx(J01**2, rel=1e-3)
    assert float(lam[1]) == pytest.approx(J11**2, rel=1e-3)
    assert float(lam[2]) == pytest.approx(J11**2, rel=1e-3)  # double


def ellipse_lambda1(a, b):
    """First Dirichlet eigenvalue of the ellipse with semi-axes a > b, rescaled to area pi, from
    the first zero in q of the radial Mathieu function Mc^(1)_0(xi_0, q): lambda = 4 q / c^2.
    """
    c = np.sqrt(a**2 - b**2)
    xi0 = np.arccosh(a / c)
    g = lambda q: special.mathieu_modcem1(0, q, xi0)[0]
    qs = np.linspace(0.05, 10, 400)
    vals = np.array([g(q) for q in qs])
    i = np.flatnonzero(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    return 4 * optimize.brentq(g, qs[i], qs[i + 1]) / c**2 * a * b


def test_ellipse_matches_mathieu():
    a, b = 1.5, 1.0
    rho = lambda th: a * b / jnp.sqrt((b * jnp.cos(th)) ** 2 + (a * jnp.sin(th)) ** 2)
    lam = float(Drum(1)(polar_candidate(rho)))
    ref = ellipse_lambda1(a, b)
    assert ref == pytest.approx(6.2370, abs=1e-4)
    assert lam == pytest.approx(ref, rel=1e-4)
    assert lam >= ref  # Rayleigh-Ritz upper bound


# catenaries


def test_hanging_chain_catenary_is_optimal():
    t = HangingChain()
    assert float(t(t.catenary)) == pytest.approx(t.optimum, abs=1e-8)
    assert float(t(lambda x, **_: x**2 - 1)) > t.optimum  # a parabola of the same length
    # scaling u does not change the chain: the length constraint fixes the amplitude
    assert float(t(lambda x, **_: 3 * t.catenary(x))) == pytest.approx(t.optimum, abs=1e-8)


def test_catenoid_critical_ratios():
    t_star = optimize.brentq(lambda t: t * np.tanh(t) - 1, 0.5, 2.0)
    assert t_star / np.cosh(t_star) == pytest.approx(0.6627, abs=1e-4)
    assert catenoid_parameters(0.67) == []
    excess = lambda h: catenoid_area(catenoid_parameters(h)[0], h) - 2 * np.pi
    assert optimize.brentq(excess, 0.3, 0.66) == pytest.approx(0.5277, abs=1e-4)


def walls(delta):
    """Profile dropping linearly to the axis within delta of each ring: caps near the disks."""
    return lambda x, **_: jnp.maximum(-4.0, -2 * (1 - jnp.abs(x)) / delta)


def test_soap_film_catenoid_below_critical_ratio():
    t = SoapFilm(0.4)
    assert t.optimum == pytest.approx(t.catenoid_value)
    assert float(t(t.catenoid)) == pytest.approx(t.optimum, rel=1e-8)
    assert float(t(walls(0.01))) > t.optimum


def test_soap_film_goldschmidt_beyond_the_crossover():
    t = SoapFilm(0.6)
    assert t.optimum == 2.0
    local = float(t(t.catenoid))
    assert local == pytest.approx(t.catenoid_value, rel=1e-8)
    assert local > t.optimum + 0.2  # the deceptive local minimum
    values = [float(t(walls(delta))) for delta in (0.3, 0.1, 0.03)]
    assert values[0] > values[1] > values[2] >= t.optimum
    assert values[2] == pytest.approx(t.optimum, rel=1e-3)
