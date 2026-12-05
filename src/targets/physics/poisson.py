"""Distributed control of the Poisson equation on the unit square (Kundu & Wycoff, AISTATS 2026).

min_m J(m) = 1/2 ||v - v_d||^2 + alpha/2 ||m||^2  s.t.  -Lap v = m on (0,1)^2, v = 0 on the boundary,
with v_d = sin(4 pi x) sin(pi y). The control is m = scale * u((x, y) * 2 - 1). See README_fields.md.
"""

from typing import Callable
from jaxtyping import Float, Array, Scalar

import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np


def desired_state(x: Float[Array, "... 2"]) -> Float[Array, "..."]:
    """Kundu & Wycoff's v_d(x, y) = sin(4 pi x) sin(pi y) on the unit square."""
    return jnp.sin(4 * jnp.pi * x[..., 0]) * jnp.sin(jnp.pi * x[..., 1])


class PoissonControl:
    """Normalized reduced cost J(scale * u) / J(0) of the 5-point finite-difference problem.

    The interior nodes (i, j) / n, 0 < i, j < n, carry the control and the state; the discrete
    Dirichlet Laplacian is diagonal in the type-I sine basis, so the state solve is two dense
    sine transforms and the exact discrete optimum is a diagonal solve (closed form below).
    Integrals are h^2-weighted node sums. Dividing by J(0) = 1/2 ||v_d||^2 makes the do-nothing
    control score 1.
    """

    def __init__(self, n: int = 64, alpha: float = 1e-6, scale: float = 60.0):
        self.d, self.k = 2, 1
        self.n, self.alpha, self.scale = n, alpha, scale
        h = 1.0 / n
        i = np.arange(1, n)
        axis = i * h
        grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1)  # (n-1, n-1, 2)
        self.x = jnp.asarray(2 * grid.reshape(-1, 2) - 1)  # candidate inputs on [-1, 1]^2

        # DST-I: S @ S = n / 2 I, and -Lap_h sin(pi j x) sin(pi k y) = lam_jk (...)
        self.S = jnp.asarray(np.sin(np.pi * np.outer(i, i) / n))
        mu = 4 / h**2 * np.sin(np.pi * i / (2 * n)) ** 2
        self.lam = jnp.asarray(mu[:, None] + mu[None, :])
        self.vd = desired_state(jnp.asarray(grid))
        self.J0 = 0.5 * h**2 * float(jnp.sum(jnp.square(self.vd)))

        # optimality per sine mode: m_hat = lam v_hat_d / (1 + alpha lam^2), so that
        # J* / J0 = sum alpha lam^2 / (1 + alpha lam^2) v_hat_d^2 / sum v_hat_d^2
        vd_hat = self.dst(self.vd)
        w = alpha * self.lam**2 / (1 + alpha * self.lam**2)
        self.optimum = float(jnp.sum(w * vd_hat**2) / jnp.sum(vd_hat**2))
        self.m_opt = self.idst(self.lam * vd_hat / (1 + alpha * self.lam**2))

    def dst(self, a: Float[Array, "n n"]) -> Float[Array, "n n"]:
        return self.S @ a @ self.S

    def idst(self, a: Float[Array, "n n"]) -> Float[Array, "n n"]:
        return self.S @ a @ self.S / (self.n / 2) ** 2

    def state(self, m: Float[Array, "n n"]) -> Float[Array, "n n"]:
        """Solve -Lap_h v = m with v = 0 on the boundary."""
        return self.idst(self.dst(m) / self.lam)

    def cost(self, m: Float[Array, "n n"]) -> Scalar:
        """J(m) / J(0) for a control on the interior nodes."""
        h2 = 1.0 / self.n**2
        v = self.state(m)
        J = 0.5 * h2 * jnp.sum(jnp.square(v - self.vd)) + 0.5 * self.alpha * h2 * jnp.sum(jnp.square(m))
        return J / self.J0

    def optimal_u(self, x: Float[Array, "2"], **_) -> Float[Array, "1"]:
        """The exact discrete optimum as a candidate u (a multiple of v_d), for the tests."""
        lam = self.lam[3, 0]  # mode (4, 1)
        coef = lam / (1 + self.alpha * lam**2) / self.scale
        return (coef * desired_state((x + 1) / 2))[None]

    @eqx.filter_jit
    def __call__(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Scalar:
        u = jax.vmap(lambda x: f(x, **f_kwargs))(self.x)[:, 0]
        # clip only guards against non-finite candidates, far outside the prior's range
        u = jnp.clip(jnp.nan_to_num(u), -1e6, 1e6)
        return self.cost(self.scale * u.reshape(self.n - 1, self.n - 1))
