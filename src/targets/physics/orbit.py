"""Maximum-radius orbit transfer with constant low thrust (Bryson & Ho 1975, Sec. 2.5).

Canonical units (mu = r(0) = 1): state (r, v_r, v_t), mass m(t) = 1 - 0.0749 t, thrust
T = 0.1405, fixed final time tf = 3.32, start on the circular orbit (1, 0, 1):

    r' = v_r,   v_r' = v_t^2 / r - 1 / r^2 + T d_r / m,   v_t' = -v_r v_t / r + T d_t / m,

with the thrust direction (d_r, d_t) a unit vector. Candidate: k = 2 outputs (a, b) at
t = 1.66 (x + 1), direction (d_r, d_t) = (a, b) / |(a, b)| (tangential (0, 1) if |(a, b)| = 0),
so the direction angle never wraps. RK4 with 250 steps, u at the nodes and midpoints.

Objective: J(u) = -r(tf) + 5 |(v_r(tf), v_t(tf) - r(tf)^-1/2)|, an exact (non-squared) penalty
on the circular-orbit terminal conditions; the weight 5 exceeds the norm of the terminal
multipliers (about 1.9), so the penalized optimum equals the constrained one. Reference:
r* = 1.5253 (Bryson & Ho); our direct optimization (smoothed penalty, continuation) gives
r* = 1.525278, J* = -1.525276, identical with 250 and 1000 steps.
"""

from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Scalar

from ._mechanics_utils import lbfgs, on_grid

THRUST, MDOT, TF = 0.1405, 0.0749, 3.32
WEIGHT = 5.0
R_REFERENCE = 1.5253  # Bryson & Ho (1975)


class OrbitTransfer:
    """Negative final radius plus exact terminal-orbit penalty, to minimize."""

    def __init__(self, n_steps: int = 250, weight: float = WEIGHT):
        self.d, self.k = 1, 2
        self.optimum = None
        self.reference = -R_REFERENCE
        self.n_steps, self.weight = n_steps, weight
        self.dt = TF / n_steps
        self.s = jnp.linspace(-1.0, 1.0, 2 * n_steps + 1)  # nodes and midpoints

    @staticmethod
    def directions(ab: Float[Array, "n 2"]) -> Float[Array, "n 2"]:
        """Unconstrained (a, b) -> unit (radial, tangential) thrust directions."""
        norm = jnp.linalg.norm(ab, axis=-1, keepdims=True)
        unit = ab / jnp.where(norm > 0, norm, 1.0)
        return jnp.where(norm > 0, unit, jnp.array([0.0, 1.0]))

    @staticmethod
    def _rhs(state, t, d):
        r, vr, vt = state
        r = jnp.maximum(r, 0.05)  # never reached in practice, keeps any input finite
        m = 1 - MDOT * t
        return jnp.stack([vr, vt * vt / r - 1 / (r * r) + THRUST * d[0] / m,
                          -vr * vt / r + THRUST * d[1] / m])

    def final_state(self, d: Float[Array, "n 2"]) -> Float[Array, "3"]:
        dt = self.dt

        def step(state, i):
            t = i * dt
            d0, d1, d2 = d[2 * i], d[2 * i + 1], d[2 * i + 2]
            k1 = self._rhs(state, t, d0)
            k2 = self._rhs(state + dt / 2 * k1, t + dt / 2, d1)
            k3 = self._rhs(state + dt / 2 * k2, t + dt / 2, d1)
            k4 = self._rhs(state + dt * k3, t + dt, d2)
            return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), None

        return jax.lax.scan(step, jnp.array([1.0, 0.0, 1.0]), jnp.arange(self.n_steps))[0]

    def objective(self, d: Float[Array, "n 2"], eps: float = 0.0) -> Scalar:
        r, vr, vt = self.final_state(d)
        miss = vr**2 + (vt - 1 / jnp.sqrt(jnp.maximum(r, 0.05))) ** 2
        return -r + self.weight * jnp.sqrt(miss + eps**2)

    @eqx.filter_jit
    def __call__(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Scalar:
        return self.objective(self.directions(on_grid(f, self.s, **f_kwargs)))


def solve(target: OrbitTransfer, epss=(1e-2, 1e-3, 1e-4, 1e-5, 1e-6), maxiter: int = 2000) -> np.ndarray:
    """Direct optimization of the thrust angle on the grid (L-BFGS, jax gradients), smoothing
    the penalty with eps -> 0. Returns (n, 2) unit directions."""
    angle = lambda phi: jnp.stack([jnp.sin(phi), jnp.cos(phi)], -1)
    t = (np.asarray(target.s) + 1) / 2
    phi = np.where(t < 0.5, 0.3, np.pi - 0.3)
    for eps in epss:
        phi = lbfgs(lambda p: target.objective(angle(p), eps), phi, maxiter)
    return np.asarray(angle(phi))
