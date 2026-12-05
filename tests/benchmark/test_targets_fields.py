import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from test_acquisition import BOX
from test_targets import random_functions

from benchmark import make_problem
from benchmark.targets.physics import PhaseGrating, PoissonControl, Topology
from benchmark.targets.physics.grating import GORI_A, GORI_EFFICIENCY, SPOTS_3X3_EFFICIENCY, gori_phase
from benchmark.targets.physics.topology import TOP88_COMPLIANCE, MBBProblem, element_stiffness, top88

NAMES = ["grating_triplicator", "grating_spots3x3", "poisson_control", "topology_mbb"]


@pytest.fixture(scope="module", params=NAMES)
def named(request):
    problem, target = make_problem(request.param, budget=4, n_init=2)
    return problem, target


def draws(problem, n=4, seeds=(0, 1, 2)):
    for seed in seeds:
        fs = random_functions(n, problem.d, seed=seed)
        for i in range(n):
            yield jax.tree.map(lambda z: z[i], fs)


def kwargs(problem):
    return dict(x_range=BOX, periodic=problem.periodic)


def test_random_draws_are_finite_deterministic_and_not_better_than_the_optimum(named):
    problem, target = named
    ys = []
    for f in draws(problem):
        y = float(target(f, **kwargs(problem)))
        assert np.isfinite(y)
        ys.append(y)
    assert float(target(f, **kwargs(problem))) == ys[-1]
    best = problem.optimum if problem.optimum is not None else target.reference
    assert min(ys) > best
    # random candidates leave O(1)-O(10) regret
    assert 0.1 < np.median(np.array(ys) - best) < 30


def test_targets_are_finite_on_extreme_candidates(named):
    problem, target = named
    for c in [0.0, 1e8, -1e8, np.nan]:
        y = target(lambda x, **_: jnp.full(1, c), **kwargs(problem))
        assert np.isfinite(float(y))


def test_evaluation_is_fast(named):
    problem, target = named
    f = next(draws(problem, n=1, seeds=(3,)))
    target(f, **kwargs(problem))
    t0 = time.perf_counter()
    jax.block_until_ready(target(f, **kwargs(problem)))
    assert time.perf_counter() - t0 < 1.0


# phase gratings


def test_gori_phase_is_the_equal_order_triplicator():
    N = 4096
    x = np.arange(N) / N
    c = np.fft.fft(np.exp(1j * np.arctan(GORI_A * np.cos(2 * np.pi * x)))) / N
    eta = np.abs(c[[-1, 0, 1]]) ** 2
    assert np.allclose(eta, eta.mean(), rtol=1e-10)
    assert eta.sum() == pytest.approx(GORI_EFFICIENCY, abs=1e-12)
    assert eta.sum() == pytest.approx(0.9256, abs=1e-4)  # Gori et al. 1999


def test_triplicator_reaches_its_optimum():
    t = PhaseGrating(d=1, M=3)
    assert t.periodic == (True,)
    y = float(t(lambda x, **_: gori_phase(x)))
    # the pixelated grating loses sinc(1 / 256)^2 ~ 5e-5 relative efficiency
    assert t.optimum < y < t.optimum + 1e-4
    # a phase offset and a period shift change nothing; perturbations only hurt
    assert float(t(lambda x, **_: gori_phase(x) + 1.0)) == pytest.approx(y, abs=1e-10)
    assert float(t(lambda x, **_: gori_phase(x) + 0.1 * jnp.sin(jnp.pi * x))) > y


def test_pixel_efficiencies_match_the_binary_grating():
    # a 0/pi grating with 50% duty cycle sends 4 / pi^2 into each first order and nothing into 0
    t = PhaseGrating(d=1, M=3)
    phi = jnp.where(jnp.arange(t.n_grid) < t.n_grid // 2, 0.0, jnp.pi)
    eta = t.efficiencies(phi)
    assert np.allclose(eta, [4 / np.pi**2, 0.0, 4 / np.pi**2], atol=1e-12)


def test_spot_array_reference_beats_the_separable_triplicator():
    t = PhaseGrating(d=2, M=3)
    assert t.optimum is None and t.periodic == (True, True)
    separable = lambda x, **_: gori_phase(x[:1]) + gori_phase(x[1:])
    y = float(t(separable))
    # 64 pixels per axis lose sinc(1 / 64)^2 ~ 8e-4 relative efficiency per axis
    assert -np.log(GORI_EFFICIENCY**2) < y < -np.log(GORI_EFFICIENCY**2) + 2e-3
    assert t.reference < y
    assert SPOTS_3X3_EFFICIENCY == pytest.approx(0.8856, abs=1e-4)


# Poisson control


def test_poisson_optimum_is_reached_and_matches_a_dense_solve():
    t = PoissonControl()
    assert float(t(t.optimal_u)) == pytest.approx(t.optimum, rel=1e-10)
    assert t.optimum == pytest.approx(0.02722, abs=1e-5)
    bump = lambda x, **_: t.optimal_u(x) + 0.05 * jnp.exp(-4 * jnp.sum(x**2))[None]
    assert float(t(bump)) > t.optimum

    # the same discrete problem on a coarse grid, from the dense 5-point optimality system
    small = PoissonControl(n=12)
    n, h = small.n - 1, 1.0 / small.n
    T = (2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)) / h**2
    A = np.kron(T, np.eye(n)) + np.kron(np.eye(n), T)
    vd = np.asarray(small.vd).ravel()
    Ainv = np.linalg.inv(A)
    m = np.linalg.solve(Ainv.T @ Ainv + small.alpha * np.eye(n * n), Ainv.T @ vd)
    assert np.allclose(np.asarray(small.state(jnp.asarray(m.reshape(n, n)))).ravel(), Ainv @ m)
    assert float(small.cost(jnp.asarray(m.reshape(n, n)))) == pytest.approx(small.optimum, rel=1e-9)


# topology optimization


def test_element_stiffness_is_symmetric_with_three_rigid_modes():
    KE = element_stiffness()
    assert np.allclose(KE, KE.T)
    assert np.sum(np.abs(np.linalg.eigvalsh(KE)) < 1e-10) == 3


def test_top88_reproduces_the_stored_reference():
    c, x, xphys, it = top88(MBBProblem())
    assert it > 200
    assert c == pytest.approx(TOP88_COMPLIANCE, rel=1e-6)
    assert xphys.mean() == pytest.approx(0.5, abs=1e-3)


def test_topology_volume_is_exact_and_the_top88_design_reaches_the_reference():
    t = Topology()
    p = t.problem
    f = next(draws(make_problem("topology_mbb", 4, 2)[0], n=1))
    assert float(jnp.mean(t.densities(f, x_range=BOX))) == pytest.approx(0.5, abs=1e-10)

    # top88's design as a candidate: u = logit(x) / beta looked up at the element centres
    _, x, _, _ = top88(p)
    u = np.log(np.clip(x, 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(x, 1e-6, 1 - 1e-6))
    u = jnp.asarray(u / t.beta)

    def design(z, **_):
        ex = jnp.clip(jnp.floor((z[0] + 1) / 2 * p.nelx), 0, p.nelx - 1).astype(int)
        ey = jnp.clip(jnp.floor((1 - z[1]) / 2 * p.nely), 0, p.nely - 1).astype(int)
        return u[ey + ex * p.nely][None]

    assert float(t(design)) == pytest.approx(t.reference, abs=1e-3)
