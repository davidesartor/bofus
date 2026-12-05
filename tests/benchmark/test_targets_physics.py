import jax
import jax.numpy as jnp
import numpy as np
import pytest

from test_acquisition import BOX
from test_targets import random_functions

from benchmark import make_problem
from benchmark.targets.physics import Brachistochrone, Newton2D, NewtonRadial
from benchmark.targets.physics.newton import newton_radial_profile, newton_radial_solution

TARGETS = [Brachistochrone, NewtonRadial, Newton2D]


@pytest.fixture(scope="module", params=TARGETS, ids=lambda t: t.__name__)
def target(request):
    return request.param()


def draws(t, n=6, seeds=(0, 1, 2)):
    for seed in seeds:
        fs = random_functions(n, t.d, k=t.k, seed=seed)
        for i in range(n):
            yield jax.tree.map(lambda z: z[i], fs)


def test_random_draws_are_finite_deterministic_and_above_the_optimum(target):
    lower = target.optimum if target.optimum is not None else target.reference
    for f in draws(target):
        y = float(target(f, x_range=BOX, periodic=target.periodic))
        assert np.isfinite(y)
        assert y == float(target(f, x_range=BOX, periodic=target.periodic))
        assert y >= lower


def test_extreme_amplitudes_stay_finite(target):
    for scale in (1e-3, 30.0, -30.0, 1e3):
        f = jax.tree.map(lambda z: z[0], random_functions(1, target.d, k=target.k, seed=3))
        f = f._replace(a=scale * f.a)
        assert np.isfinite(float(target(f, x_range=BOX, periodic=target.periodic)))
    for c in (-1e3, 0.0, 1e3):
        assert np.isfinite(float(target(lambda x, **kw: jnp.full(1, c))))


def test_brachistochrone_cycloid_and_straight_line():
    t = Brachistochrone()

    def cycloid(x, **kwargs):
        # the u giving the cycloid; s below machine precision is not resolvable from x anyway
        s = jnp.maximum((x[0] + 1) / 2, 1e-16)
        return jnp.log(t.cycloid_depth(t.width * s) / (t.depth * s))[None] / (1 - s)

    assert float(t(cycloid)) == pytest.approx(t.optimum, rel=1e-4)
    assert float(t.travel_time(cycloid)) == pytest.approx(t.time_cycloid, rel=1e-4)
    # straight line: u = 0, T = L sqrt(2 / (g depth))
    line = lambda x, **kwargs: jnp.zeros(1)
    assert float(t.travel_time(line)) == pytest.approx(np.hypot(2.0, 1.0) * np.sqrt(2.0), rel=1e-10)
    assert float(t(line)) > t.optimum


def test_brachistochrone_cycloid_closed_form():
    # width / depth = pi / 2 puts the end at the bottom of the cycloid: theta = pi, r = depth / 2
    t = Brachistochrone(width=np.pi / 2, depth=1.0, g=1.0)
    assert t.theta_end == pytest.approx(np.pi, rel=1e-12)
    assert t.time_cycloid == pytest.approx(np.pi * np.sqrt(0.5), rel=1e-12)


def test_newton_radial_reaches_newtons_body():
    t = NewtonRadial()
    r, _, p = map(jnp.asarray, newton_radial_profile(t.height))
    # softplus(u) = -h' / M, with u -> -inf on the flat front disk
    u = lambda x, **kwargs: jnp.log(jnp.expm1(jnp.maximum(jnp.interp((x[0] + 1) / 2, r, p), 1e-30)))[None]
    assert float(t(u)) == pytest.approx(t.optimum, rel=1e-4)
    # the flat disk has resistance pi, i.e. value scale
    assert float(t(lambda x, **kwargs: jnp.full(1, -1e3))) == pytest.approx(t.scale)


@pytest.mark.parametrize(
    "height, resistance",
    # Newton's radial body, int 2 pi r / (1 + h'^2) dr on the unit disk
    [(1.0, 1.17752), (1.5, 0.75259), (2.0, 0.50399)],
)
def test_newton_radial_solution_values(height, resistance):
    assert np.pi * newton_radial_solution(height)["resistance"] == pytest.approx(resistance, abs=1e-5)


def test_newton_2d_newtons_body_and_references():
    t = Newton2D()
    assert t.optimum is None and t.reference < t.radial_reference
    r, h, _ = map(jnp.asarray, newton_radial_profile(t.height))
    # v = h exactly when u = 4 h / M - 2
    u = lambda x, **kwargs: (4 * jnp.interp(jnp.sqrt(jnp.sum(x**2) + 1e-30), r, h) / t.height - 2)[None]
    y = float(t(u))
    # the grid and the slope set cost about 2% on the smooth radial body
    assert t.radial_reference <= y <= 1.03 * t.radial_reference
    assert float(t(lambda x, **kwargs: jnp.full(1, 5.0))) == pytest.approx(t.scale)
    # the body is concave and within [0, M]
    hx, _ = t.body(u)
    assert bool((hx >= -1e-12).all() and (hx <= t.height + 1e-12).all())


@pytest.mark.parametrize("name, d", [("brachistochrone", 1), ("newton_radial", 1), ("newton_2d", 2)])
def test_registered(name, d):
    problem, target = make_problem(name, budget=4, n_init=2)
    assert (problem.d, problem.k, problem.x_range) == (d, 1, (-1.0, 1.0))
    assert problem.periodic == (False,) * d
