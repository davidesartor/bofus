"""Quantum optimal control: shape two bounded control pulses to steer a qubit or a transmon.

The candidate f: [-1, 1] -> R^2 (k = 2) maps to pulses u_x(t), u_y(t) = omega_max tanh(f(s)) with
t = T (s + 1) / 2. In units hbar = 1 and with time in units of the gate duration (T = 1 by
default), the qubit Hamiltonian in the frame of the drive carrier is

    H(t) = delta / 2 sz + u_x(t) / 2 sx + u_y(t) / 2 sy,

and the transmon keeps its third level, H = sum_j (delta j + alpha j (j - 1) / 2) |j><j| +
u_x / 2 (a + a^dag) + u_y / 2 i (a^dag - a), which restricts to the qubit Hamiltonian (up to a
constant) on {|0>, |1>}. The Schroedinger equation is integrated with an exponential midpoint rule
on n_steps piecewise-constant steps (closed-form SU(2) exponentials, Hermitian eigendecompositions
for three levels). The objective is the infidelity 1 - F, F the transfer probability |<1|U|0>|^2
or the average gate fidelity on the computational subspace. See README_quantum.md.
"""

from typing import Callable

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Complex, Float, Scalar

X_GATE = np.array([[0, 1], [1, 0]], dtype=complex)


def qubit_propagator(
    ux: Float[Array, "n"], uy: Float[Array, "n"], delta: float, dt: float
) -> Complex[Array, "2 2"]:
    """Time-ordered product of exp(-i dt (delta sz + ux sx + uy sy) / 2) over the steps."""
    # exp(-i theta n.sigma / 2) = cos(theta / 2) - i sin(theta / 2) n.sigma, theta = |b| dt
    bz = jnp.full_like(ux, delta)
    theta = jnp.sqrt(ux**2 + uy**2 + bz**2) * dt
    c = jnp.cos(theta / 2)
    sinc = dt / 2 * jnp.sinc(theta / (2 * jnp.pi))  # sin(theta / 2) / |b|, finite at b = 0
    nx, ny, nz = sinc * ux, sinc * uy, sinc * bz
    steps = jnp.stack(
        [
            jnp.stack([c - 1j * nz, -1j * nx - ny], axis=-1),
            jnp.stack([-1j * nx + ny, c + 1j * nz], axis=-1),
        ],
        axis=-2,
    )
    return product(steps)


def transmon_propagator(
    ux: Float[Array, "n"], uy: Float[Array, "n"], delta: float, alpha: float, dt: float, levels: int = 3
) -> Complex[Array, "levels levels"]:
    """Time-ordered product of exp(-i dt H) for the truncated anharmonic oscillator."""
    j = jnp.arange(levels)
    drift = jnp.diag(delta * j + alpha * j * (j - 1) / 2).astype(complex)
    a = jnp.diag(jnp.sqrt(j[1:]), 1).astype(complex)  # annihilation
    hx, hy = (a + a.T) / 2, 1j * (a.T - a) / 2
    hs = drift + ux[:, None, None] * hx + uy[:, None, None] * hy
    lam, vec = jnp.linalg.eigh(hs)
    steps = jnp.einsum("nij,nj,nkj->nik", vec, jnp.exp(-1j * dt * lam), vec.conj())
    return product(steps)


def product(steps: Complex[Array, "n m m"]) -> Complex[Array, "m m"]:
    """U_n ... U_2 U_1, later steps on the left."""
    return jax.lax.associative_scan(lambda early, late: late @ early, steps)[-1]


def average_gate_fidelity(u: Complex[Array, "m m"], target: Complex[Array, "n n"]) -> Scalar:
    """(|Tr(V^dag M)|^2 + Tr(M^dag M)) / (n (n + 1)), M the computational block of u.

    Average fidelity over Haar-random computational states, leakage out of the block included
    (Pedersen, Moller and Molmer 2007); the standard (|Tr|^2 + n) / (n (n + 1)) when M is unitary.
    """
    n = target.shape[0]
    m = u[:n, :n]
    overlap = jnp.abs(jnp.trace(target.conj().T @ m)) ** 2
    return (overlap + jnp.real(jnp.trace(m.conj().T @ m))) / (n * (n + 1))


class PulseControl:
    """Infidelity 1 - F of the pulses omega_max tanh(f) on [0, duration], optimum 0."""

    def __init__(
        self,
        propagator: Callable[[Float[Array, "n"], Float[Array, "n"], float], Complex[Array, "m m"]],
        fidelity: Callable[[Complex[Array, "m m"]], Scalar],
        omega_max: float,
        duration: float = 1.0,
        n_steps: int = 512,
    ):
        self.d, self.k = 1, 2
        self.optimum = 0.0
        self.propagator, self.fidelity = propagator, fidelity
        self.omega_max, self.duration, self.n_steps = omega_max, duration, n_steps
        self.dt = duration / n_steps
        # midpoints of the steps, in time and on the candidate's [-1, 1]
        self.t = self.dt * (jnp.arange(n_steps) + 0.5)
        self.s = 2 * self.t / duration - 1

    def pulses_at(self, f: Callable[..., Float[Array, "2"]], **f_kwargs) -> Float[Array, "n 2"]:
        """Bounded amplitudes (u_x, u_y) at the step midpoints."""
        return self.omega_max * jnp.tanh(jax.vmap(lambda s: f(s[None], **f_kwargs))(self.s))

    def infidelity(self, ux: Float[Array, "n"], uy: Float[Array, "n"]) -> Scalar:
        """1 - F for pulse samples at the step midpoints, clipped at 0 against rounding."""
        u = self.propagator(ux, uy, self.dt)
        return jnp.maximum(1.0 - self.fidelity(u), 0.0)

    @eqx.filter_jit
    def __call__(self, f: Callable[..., Float[Array, "2"]], **f_kwargs) -> Scalar:
        u = self.pulses_at(f, **f_kwargs)
        return self.infidelity(u[:, 0], u[:, 1])


class QubitTransfer(PulseControl):
    """|0> -> |1> on a detuned qubit: 1 - |<1|U(T)|0>|^2.

    Defaults delta = 4 pi, omega_max = 2 pi, T = 1. A circularly polarized pi pulse at the detuning,
    u = (pi / T)(cos delta t, sin delta t), is exact (see circular_pi_pulse), using half of
    omega_max; with |u_x|, |u_y| <= omega_max the transfer takes about T / 2 or less.
    """

    def __init__(self, delta: float = 4 * np.pi, omega_max: float = 2 * np.pi, n_steps: int = 512):
        self.delta = delta
        propagator = lambda ux, uy, dt: qubit_propagator(ux, uy, delta, dt)
        fidelity = lambda u: jnp.abs(u[1, 0]) ** 2
        super().__init__(propagator, fidelity, omega_max, 1.0, n_steps)


class QubitGate(PulseControl):
    """X gate on a detuned qubit: 1 - average gate fidelity.

    The circular pi pulse gives U(T) = R_z(delta T) R_x(pi) = (-1)^m (-i X) when delta T = 2 pi m,
    so the default delta = 4 pi makes it an exact X gate up to a global phase.
    """

    def __init__(self, delta: float = 4 * np.pi, omega_max: float = 2 * np.pi, n_steps: int = 512):
        self.delta = delta
        propagator = lambda ux, uy, dt: qubit_propagator(ux, uy, delta, dt)
        target = jnp.asarray(X_GATE)
        super().__init__(propagator, lambda u: average_gate_fidelity(u, target), omega_max, 1.0, n_steps)


class TransmonGate(PulseControl):
    """X gate on a three-level transmon with anharmonicity alpha: leakage to |2> and phase errors.

    Defaults: resonant drive (delta = 0), alpha = -6 pi (|alpha| T / 2 pi = 3, a 15 ns gate at
    -200 MHz), omega_max = 4 pi. A Gaussian pi pulse gives 1 - F = 1.5e-2, DRAG (u_x + i u_y =
    Omega - i Omega' / (2 alpha)) 1.7e-4, GRAPE 1 - F < 1e-13 (see grape), so the
    infimum 0 is attained to numerical precision.
    """

    def __init__(
        self, alpha: float = -6 * np.pi, delta: float = 0.0, omega_max: float = 4 * np.pi, n_steps: int = 512
    ):
        self.alpha, self.delta = alpha, delta
        propagator = lambda ux, uy, dt: transmon_propagator(ux, uy, delta, alpha, dt)
        target = jnp.asarray(X_GATE)
        super().__init__(propagator, lambda u: average_gate_fidelity(u, target), omega_max, 1.0, n_steps)


def circular_pi_pulse(target: PulseControl) -> Callable[..., Float[Array, "2"]]:
    """Candidate whose pulses are (pi / T)(cos delta t, sin delta t): a pi rotation in the rotating frame."""
    amplitude = np.pi / target.duration

    def f(s, **_):
        t = target.duration * (s[0] + 1) / 2
        u = amplitude * jnp.stack([jnp.cos(target.delta * t), jnp.sin(target.delta * t)])
        return jnp.arctanh(u / target.omega_max)

    return f


def drag_pulse(
    target: TransmonGate, beta: float = -0.5, stark: float = 0.0, width: float = 0.2
) -> Callable[..., Float[Array, "2"]]:
    """Candidate for a Gaussian pi pulse Omega(t) with DRAG: envelope u_x + i u_y equal to

        (Omega + i beta Omega' / alpha) exp(i phi),  phi(t) = stark / alpha int_0^t Omega^2,

    beta = 0 = stark the plain Gaussian; the phase ramp tracks the AC Stark shift of |1> by |2>
    (Motzoi et al. 2009). The Gaussian is shifted to vanish at both ends and scaled to area pi.
    """
    T, alpha = target.duration, target.alpha
    g = lambda t: jnp.exp(-0.5 * ((t - T / 2) / (width * T)) ** 2)
    ts = np.linspace(0.0, T, 8193)
    area = np.trapezoid(np.asarray(g(ts)) - float(g(0.0)), ts)
    omega = lambda t: np.pi * (g(t) - g(0.0)) / area
    # cumulative phase on a fine grid, interpolated
    rate = stark / alpha * np.asarray(omega(ts)) ** 2
    phase = np.concatenate([[0.0], np.cumsum((rate[1:] + rate[:-1]) / 2 * np.diff(ts))])

    def f(s, **_):
        t = T * (s[0] + 1) / 2
        envelope = (omega(t) + 1j * beta * jax.grad(omega)(t) / alpha) * jnp.exp(1j * jnp.interp(t, ts, phase))
        u = jnp.stack([envelope.real, envelope.imag])
        return jnp.arctanh(u / target.omega_max)

    return f


def grape(
    target: PulseControl,
    init: Callable[..., Float[Array, "2"]],
    n_segments: int = 64,
    max_iter: int = 2000,
) -> tuple[float, np.ndarray]:
    """GRAPE: L-BFGS on piecewise-constant pre-tanh controls, gradients by JAX autodiff.

    The controls are n_segments constant values per channel, started from init's averages; the
    simulation is the target's own (same steps and bound). Returns the best infidelity and the
    (n_segments, 2) pre-tanh controls. Offline use, for reference values.
    """
    from scipy.optimize import minimize

    per = target.n_steps // n_segments
    z0 = jax.vmap(lambda s: init(s[None]))(target.s).reshape(n_segments, per, 2).mean(axis=1)

    def loss(z):
        u = target.omega_max * jnp.tanh(jnp.repeat(z.reshape(n_segments, 2), per, axis=0))
        return jnp.log(target.infidelity(u[:, 0], u[:, 1]) + 1e-16)

    value_and_grad = jax.jit(jax.value_and_grad(loss))
    fun = lambda z: tuple(np.asarray(v, dtype=float) for v in value_and_grad(jnp.asarray(z)))
    res = minimize(fun, np.asarray(z0).ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=max_iter, gtol=0.0, ftol=0.0))
    z = res.x.reshape(n_segments, 2)
    u = target.omega_max * jnp.tanh(jnp.repeat(jnp.asarray(z), per, axis=0))
    return float(target.infidelity(u[:, 0], u[:, 1])), z
