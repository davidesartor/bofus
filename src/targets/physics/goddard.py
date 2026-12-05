"""Goddard rocket, maximum altitude (COPS 3.0 problem, Dolan, More & Munson 2004).

Nondimensional COPS data: h(0) = 1, v(0) = 0, m(0) = 1, g0 = 1, Tmax = 3.5,
c = 0.5 (exhaust speed), final (dry) mass mf = 0.6, drag D = Dc v^2 exp(-hc (h - 1)),
Dc = 310, hc = 500:

    h' = v,   v' = (T - D) / m - 1 / h^2,   m' = -T / c.

Free final time. Black-box version: the control acts on the fixed window t in [0, 0.2]
(slightly past the COPS optimal final time 0.1987), t = 0.1 (x + 1). Thrust
T(t) = 3.5 sigmoid(u(t)), held constant on each RK4 step (u at the step midpoints), set to zero
after the window and capped on each step so that m never drops below mf (the fuel runs out;
the remaining thrust is lost). Fixed-step RK4 with dt = 2e-4 over [0, 0.4], long enough to
coast to apogee for any thrust history in the window; the rocket rests on the pad (h >= 1,
v >= 0 there) while thrust is below its weight. The final time is thus replaced by the apogee:
the score is the maximum altitude over the grid (the free-final-time optimum, since unburned
fuel only lowers the apogee).

Objective: J(u) = -1000 (h_apogee - 1), the altitude gain in units of 1e-3 h0, so that random
candidates have O(0.1-10) regret. Reference: h* = 1.01284 (COPS 3.0), 1.012836 (GAMS/CONOPT log);
our direct shooting on the 1000-step control grid gives h* = 1.0128369 with the apogee at
t = 0.1987, so we store h* = 1.012837, J* = -12.837.
"""

from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Scalar

from ._mechanics_utils import lbfgs, on_grid

H0, V0, M0, G0 = 1.0, 0.0, 1.0, 1.0
TC, HC, VC, MC = 3.5, 500.0, 620.0, 0.6
C = 0.5 * np.sqrt(G0 * H0)
MF = MC * M0
DC = 0.5 * VC * M0 / G0
TMAX = TC * G0 * M0
# COPS 3.0: 1.01284 (5 digits); GAMS/CONOPT log: 1.012836; our 1000-step shooting: 1.0128369
H_REFERENCE = 1.012837
SCALE = 1000.0


class Goddard:
    """Negative scaled apogee altitude gain of the Goddard rocket, to minimize."""

    def __init__(self, t_control: float = 0.2, t_end: float = 0.4, n_steps: int = 2000):
        self.d, self.k = 1, 1
        self.optimum = None
        self.reference = -SCALE * (H_REFERENCE - H0)
        self.dt = t_end / n_steps
        self.n_control = round(t_control / self.dt)
        self.n_steps = n_steps
        t = (np.arange(self.n_control) + 0.5) * self.dt  # step midpoints in the window
        self.s = jnp.asarray(2 * t / t_control - 1)

    @staticmethod
    def _rhs(state, thrust):
        h, v, m = state
        drag = DC * v * v * jnp.exp(-HC * (h - H0) / H0)
        return jnp.stack([v, (thrust - drag) / m - G0 * (H0 / h) ** 2, -thrust / C])

    def altitudes(self, thrust: Float[Array, "n_control"]) -> Float[Array, "n_steps"]:
        """Altitude after each RK4 step for the thrust on each control step."""
        dt = self.dt
        thrust = jnp.zeros(self.n_steps).at[: self.n_control].set(thrust)

        def step(state, thrust):
            thrust = jnp.clip(thrust, 0.0, (state[2] - MF) * C / dt)  # no burning below mf
            k1 = self._rhs(state, thrust)
            k2 = self._rhs(state + dt / 2 * k1, thrust)
            k3 = self._rhs(state + dt / 2 * k2, thrust)
            k4 = self._rhs(state + dt * k3, thrust)
            h, v, m = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            ground = h < H0  # resting on the pad
            state = jnp.stack([jnp.maximum(h, H0), jnp.where(ground, jnp.maximum(v, 0.0), v), m])
            return state, state[0]

        return jax.lax.scan(step, jnp.array([H0, V0, M0]), thrust)[1]

    def objective(self, u: Float[Array, "n_control"]) -> Scalar:
        thrust = TMAX * jax.nn.sigmoid(u)
        return -SCALE * (self.altitudes(thrust).max() - H0)

    @eqx.filter_jit
    def __call__(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Scalar:
        return self.objective(on_grid(f, self.s, **f_kwargs)[:, 0])


def solve(target: Goddard, maxiter: int = 3000) -> np.ndarray:
    """Direct shooting: L-BFGS on the control-step logits with jax gradients."""
    return lbfgs(target.objective, np.zeros(target.n_control), maxiter)
