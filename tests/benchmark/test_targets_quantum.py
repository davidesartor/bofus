import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import mathieu_a

from test_acquisition import BOX
from test_targets import random_functions

from benchmark import make_problem
from benchmark.targets.physics import (
    CoupledOscillator,
    DoubleWell,
    MathieuRing,
    QubitGate,
    QubitTransfer,
    TransmonGate,
    TripleWell,
)
from benchmark.targets.physics.quantum import finite_difference_energies
from benchmark.targets.physics.qubit import circular_pi_pulse, drag_pulse, grape

GROUND = [DoubleWell, MathieuRing, TripleWell, CoupledOscillator]
CONTROL = [QubitTransfer, QubitGate, TransmonGate]


@pytest.fixture(scope="module", params=GROUND + CONTROL, ids=lambda c: c.__name__)
def target(request):
    return request.param()


def draws(t, n=16, seed=0):
    fs = random_functions(n, t.d, k=t.k, seed=seed)
    return [jax.tree.map(lambda z: z[i], fs) for i in range(n)]


def test_random_draws_are_finite_deterministic_and_above_optimum(target):
    kwargs = dict(x_range=BOX, periodic=getattr(target, "periodic", None))
    fs = draws(target)
    ys = np.array([float(target(f, **kwargs)) for f in fs])
    assert np.isfinite(ys).all()
    # Rayleigh quotients are variational upper bounds, infidelities are >= 0
    assert (ys >= target.optimum).all()
    # random draws stay within O(1)-O(10) regret
    assert (ys - target.optimum).max() < 20.0
    assert float(target(fs[0], **kwargs)) == ys[0]


def test_extreme_candidates_stay_finite(target):
    for c in [0.0, 1e-30, 1e8, -1e8]:
        y = float(target(lambda x, **_: jnp.full(target.k, c)))
        assert np.isfinite(y) and y >= target.optimum


@pytest.mark.parametrize("cls", GROUND, ids=lambda c: c.__name__)
def test_ground_state_reaches_the_reference_energy(cls):
    t = cls()
    u = lambda s, **_: (t.ground_state(s) / t.window(s))[None]
    assert float(t(u)) == pytest.approx(t.optimum, abs=1e-6)
    # a perturbed ground state is strictly worse
    bumped = lambda s, **_: u(s) + 0.1 * jnp.exp(-jnp.sum((s - 0.2) ** 2) / 0.02)
    assert float(t(bumped)) > t.optimum + 1e-4


def test_zero_wavefunction_falls_back_smoothly():
    t = DoubleWell()
    assert float(t(lambda s, **_: jnp.zeros(1))) == pytest.approx(t.fallback / t.energy_unit)


def test_mathieu_reference_matches_plane_waves():
    t = MathieuRing()
    assert t.optimum == pytest.approx(t.plane_wave_energy, abs=1e-12)
    q = t.V0 * (t.L / np.pi) ** 2
    assert t.ground_energy == pytest.approx(mathieu_a(0, q) * (np.pi / t.L) ** 2 / 2)


def test_ring_candidates_wrap():
    # a periodic candidate centred on the seam, where the well is, beats the same bump in the middle
    t = MathieuRing()
    f = lambda c: (lambda s, **_: jnp.exp(-0.5 * (jnp.sin(jnp.pi * (s - c) / 2) / 0.4) ** 2))
    assert float(t(f(1.0))) < float(t(f(0.0)))


@pytest.mark.parametrize("cls, n", [(DoubleWell, (511, 1023)), (TripleWell, (127, 255))])
def test_galerkin_reference_matches_finite_differences(cls, n):
    t = cls()
    coarse, fine = (finite_difference_energies(t.potential, t.d, t.scale, m) for m in n)
    richardson = (4 * fine - coarse) / 3
    np.testing.assert_allclose(richardson, t.energies, atol=1e-5)
    # second-order finite differences approach the Ritz upper bound from below
    assert (coarse < fine).all() and (fine < t.energies).all()


def test_double_well_has_a_tunnelling_doublet():
    t = DoubleWell()
    split = t.energies[1] - t.energies[0]
    assert 0.05 < split < 0.2 and t.energies[1] < t.a * t.b**4


def test_triple_well_ground_state_is_non_separable():
    t = TripleWell()
    s = jnp.linspace(-0.9, 0.9, 7)
    psi = jax.vmap(jax.vmap(lambda a, b: t.ground_state(jnp.stack([a, b])), (None, 0)), (0, None))(s, s)
    sv = np.linalg.svd(np.asarray(psi), compute_uv=False)
    assert sv[1] / sv[0] > 1e-2


@pytest.mark.parametrize("cls", [QubitTransfer, QubitGate])
def test_circular_pi_pulse_is_exact(cls):
    t = cls()
    assert float(t(circular_pi_pulse(t))) < 1e-7


def test_drag_beats_gaussian_on_the_transmon():
    t = TransmonGate()
    gaussian, drag = float(t(drag_pulse(t, beta=0.0))), float(t(drag_pulse(t)))
    assert gaussian > 1e-2 and drag < 1e-3


def test_grape_reaches_zero_on_the_transmon():
    t = TransmonGate()
    best, _ = grape(t, drag_pulse(t), n_segments=32, max_iter=200)
    assert best < 1e-8


@pytest.mark.parametrize(
    "name",
    [
        "quantum_double_well",
        "quantum_mathieu_ring",
        "quantum_triple_well",
        "quantum_oscillator3d",
        "qubit_transfer",
        "qubit_x_gate",
        "transmon_x_gate",
    ],
)
def test_registered(name):
    problem, t = make_problem(name, budget=4, n_init=2)
    assert (problem.d, problem.k, problem.optimum) == (t.d, t.k, t.optimum)
    assert problem.periodic == ((True,) if name == "quantum_mathieu_ring" else None)
