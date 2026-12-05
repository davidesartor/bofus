"""Gradient-index lenses: design a radially symmetric refractive index n(r) on the unit disk.

The candidate u acts on x in [-1, 1] through x = 2 r^2 - 1 (a function of r^2 is smooth at the
centre). The index is

    n(r) = 1 + 2 sigmoid(u(2 r^2 - 1)) (1 - r^2),    so 1 <= n < 3 and n = 1 at the rim,

which keeps the lens index-matched to the air outside (no refraction at the rim). Rays obey
d/ds (n dr/ds) = grad n, integrated in the optical parameter dt = ds / n where it reads
dr/dt = p, dp/dt = grad(n^2) / 2 with |p| = n, by fixed-step RK4, vmapped over a fan of rays.
The objective is the mean squared distance between the rim point where each ray leaves the
disk and the design focus, 0 exactly for the known perfect lens. See README_classical.md.
"""

from typing import Callable
from jaxtyping import Float, Array, Scalar

import jax
import jax.numpy as jnp
import equinox as eqx

CONTRAST = 2.0  # n - 1 = CONTRAST sigmoid(u) (1 - r^2)


def index_squared(f: Callable, q: Scalar, f_kwargs: dict) -> Scalar:
    """n^2 at squared radius q, 1 outside the disk."""
    x = jnp.clip(2 * q - 1, -1.0, 1.0)[None]
    s = jax.nn.sigmoid(f(x, **f_kwargs)[0])
    n = 1 + CONTRAST * s * jnp.maximum(1 - q, 0.0)
    return n**2


def u_from_index(n: Callable[[Float[Array, ""]], Float[Array, ""]]) -> Callable:
    """The candidate u(x) whose index is n(r) (inverse transform, for tests and references)."""

    def u(x, **_):
        q = jnp.minimum((x[0] + 1) / 2, 1 - 1e-6)  # the rim value is the limit
        s = (n(jnp.sqrt(q)) - 1) / (CONTRAST * (1 - q))
        return jnp.log(s / (1 - s))[None]

    return u


def luneburg_index(r):
    return jnp.sqrt(2 - r**2)


def fisheye_index(r):
    return 2 / (1 + r**2)


class GRINLens:
    """Mean squared miss distance at the focus of rays traced through a radial index profile.

    source="plane": parallel rays along +x1 with heights b in (-1, 1), focus at (1, 0); the
        perfect lens with n(1) = 1 is the Luneburg lens n = sqrt(2 - r^2).
    source="rim": a point source at (-1, 0) on the rim emitting at angles in (-pi/2, pi/2),
        image at (1, 0); the perfect lens is Maxwell's fish-eye n = 2 / (1 + r^2).
    """

    def __init__(
        self,
        source: str = "plane",
        n_rays: int = 64,
        n_steps: int = 600,
        t_max: float = 6.0,
        scale: float = 10.0,
    ):
        self.d, self.k = 1, 1
        self.optimum = 0.0
        self.source, self.n_steps, self.dt = source, n_steps, t_max / n_steps
        self.scale = scale
        mid = (jnp.arange(n_rays) + 0.5) / n_rays  # midpoint fan, avoids exactly grazing rays
        if source == "plane":
            b = 2 * mid - 1
            self.r0 = jnp.stack([-jnp.sqrt(1 - b**2), b], axis=-1)
            self.p0 = jnp.stack([jnp.ones_like(b), jnp.zeros_like(b)], axis=-1)
        elif source == "rim":
            alpha = jnp.pi * (mid - 0.5)
            self.r0 = jnp.stack([-jnp.ones_like(alpha), jnp.zeros_like(alpha)], axis=-1)
            self.p0 = jnp.stack([jnp.cos(alpha), jnp.sin(alpha)], axis=-1)  # |p| = n(1) = 1
        else:
            raise ValueError(f"unknown source {source!r}")
        self.focus = jnp.array([1.0, 0.0])

    def exit_points(self, f: Callable, **f_kwargs) -> Float[Array, "rays 2"]:
        """Where each ray leaves the disk (its position at t_max if it never does)."""
        dh = jax.grad(lambda q: index_squared(f, q, f_kwargs))

        def rhs(state):
            r, p = state
            return p, dh(r @ r) * r  # grad n^2(|r|^2) / 2 = h'(q) r

        def rk4(state):
            dt = self.dt
            k1 = rhs(state)
            k2 = rhs(jax.tree.map(lambda s, k: s + dt / 2 * k, state, k1))
            k3 = rhs(jax.tree.map(lambda s, k: s + dt / 2 * k, state, k2))
            k4 = rhs(jax.tree.map(lambda s, k: s + dt * k, state, k3))
            return jax.tree.map(
                lambda s, a, b, c, d: s + dt / 6 * (a + 2 * b + 2 * c + d), state, k1, k2, k3, k4
            )

        def trace(r0, p0):
            def step(carry, _):
                r, p, done, exit_point = carry
                r_new, p_new = rk4((r, p))
                leaving = (r_new @ r_new >= 1) & (r_new @ p_new > 0) & ~done
                # crossing of the unit circle on the chord from r to r_new
                dr = r_new - r
                a, b, c = dr @ dr, 2 * r @ dr, r @ r - 1
                tau = (-b + jnp.sqrt(jnp.maximum(b**2 - 4 * a * c, 0.0))) / (2 * a + 1e-30)
                crossing = r + jnp.clip(tau, 0.0, 1.0) * dr
                exit_point = jnp.where(leaving, crossing, exit_point)
                done = done | leaving
                # rays that left fly straight in the air (n = 1) and are no longer tracked
                r_new = jnp.where(done, r, r_new)
                p_new = jnp.where(done, p, p_new)
                return (r_new, p_new, done, exit_point), None

            init = (r0, p0, jnp.array(False), r0)
            (r, _, done, exit_point), _ = jax.lax.scan(step, init, None, length=self.n_steps)
            return jnp.where(done, exit_point, r)

        return jax.vmap(trace)(self.r0, self.p0)

    @eqx.filter_jit
    def __call__(self, f: Callable[..., Float[Array, "1"]], **f_kwargs) -> Scalar:
        """scale * mean |exit point - focus|^2 over the fan."""
        e = self.exit_points(f, **f_kwargs)
        miss = jnp.sum(jnp.square(e - self.focus), axis=-1)
        return self.scale * jnp.mean(jnp.where(jnp.isfinite(miss), miss, 4.0))
