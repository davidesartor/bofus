import jax
import jax.numpy as jnp
import numpy as np
import pytest

from test_acquisition import BOX
from test_targets import random_functions

from benchmark import make_problem
from benchmark.targets.physics import Column, Goddard, OrbitTransfer
from benchmark.targets.physics import column, goddard, orbit
from benchmark.targets.physics._mechanics_utils import interpolant

NAMES = ["column_pinned", "column_clamped", "goddard", "orbit_transfer"]


def draws(t, n=6, seed=0):
    fs = random_functions(n, t.d, k=t.k, seed=seed)
    return [jax.tree.map(lambda z: z[i], fs) for i in range(n)]


@pytest.fixture(scope="module")
def targets():
    return {name: make_problem(name, budget=4, n_init=2) for name in NAMES}


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_draws_are_finite_deterministic_and_not_better(targets, name, seed):
    problem, t = targets[name]
    assert (problem.d, problem.k) == (t.d, t.k) and t.d == 1
    assert problem.optimum == t.optimum
    ys = jnp.array([t(f, x_range=BOX) for f in draws(t, seed=seed)])
    assert bool(jnp.isfinite(ys).all())
    f = draws(t, n=1, seed=seed)[0]
    assert float(t(f, x_range=BOX)) == float(t(f, x_range=BOX))
    # random candidates are well above the optimum / reference
    assert bool((ys > t.reference + 0.05).all())


@pytest.mark.parametrize("name", NAMES)
def test_extreme_candidates_stay_finite(targets, name):
    _, t = targets[name]
    f = draws(t, n=1)[0]
    for c in [0.0, 1e3, -1e3, 1e30]:  # same pytree structure, compiled once
        assert bool(jnp.isfinite(t(f._replace(a=c * f.a), x_range=BOX)))


def test_column_uniform_and_keller():
    t = Column("pinned")
    assert t.optimum == t.reference == pytest.approx(-4 / 3)
    assert float(t(lambda x, **_: jnp.zeros(1))) == pytest.approx(-1.0, abs=1e-9)
    # uniform loads: pi^2 (pinned) and 4 pi^2 (clamped)
    assert t.p_uniform == pytest.approx(np.pi**2, rel=1e-6)
    assert Column("clamped").p_uniform == pytest.approx(4 * np.pi**2, rel=1e-6)
    # Keller's optimal shape (A -> 0 at the ends, clipped for the softplus inverse)
    area = np.maximum(column.keller_area(np.asarray(t.s)), 1e-8)
    u = np.log(np.expm1(area))
    y = float(t(interpolant(t.s, u)))
    assert t.optimum < y < t.optimum + 3e-3


def test_column_optimization_reaches_the_reference():
    for bc, betas in [("pinned", (1e3,)), ("clamped", (50.0, 1e3, 2e4))]:
        t = Column(bc)
        u = column.solve(t, betas)
        y = float(t(interpolant(t.s, u)))
        assert t.reference <= y < t.reference + 1e-3
        if bc == "clamped":  # the optimum is bimodal
            lam = np.asarray(t.ratios(jnp.asarray(u), 2))
            assert lam[1] - lam[0] < 1e-3


def test_goddard_shooting_reaches_cops():
    t = Goddard()
    u = goddard.solve(t, maxiter=1000)
    y = float(t(interpolant(t.s, u)))
    assert y == pytest.approx(t.reference, abs=0.01)  # 1e-5 in altitude
    # full thrust from the start is close, but worse
    assert t.reference + 0.1 < float(t(lambda x, **_: jnp.full(1, 20.0))) < t.reference + 1.0


def test_orbit_optimization_reaches_bryson_ho():
    t = OrbitTransfer()
    d = orbit.solve(t, epss=(1e-2, 1e-3, 1e-4), maxiter=1000)
    y = float(t(interpolant(t.s, d)))
    assert y == pytest.approx(t.reference, abs=1e-3)
    r, vr, vt = np.asarray(t.final_state(jnp.asarray(d)))
    assert abs(vr) < 1e-3 and abs(vt - r**-0.5) < 1e-3
    # (a, b) and its positive multiples give the same directions
    assert float(t(interpolant(t.s, 3.0 * d))) == pytest.approx(y, abs=1e-12)
