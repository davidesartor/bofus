from typing import Callable
from jaxtyping import Float, Array, Scalar

import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np


def gauss_legendre(n: int, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [a, b]."""
    t, w = np.polynomial.legendre.leggauss(n)
    return a + (b - a) * (t + 1) / 2, w * (b - a) / 2


class Brachistochrone:
    """Travel time of a bead sliding without friction from (0, 0) to (width, depth) along y(x).

    y is the depth below the start (pointing down) and gravity is g. The candidate u: [-1, 1] -> R
    sets the curve through s = x / width = (t + 1) / 2 as

        y(s) = depth * s * exp((1 - s) * u(2 s - 1)),

    so both endpoints hold by construction and the curve stays strictly below the start for any u:
    every curve with y > 0 on (0, 1] has exactly one such u (the cycloid has a log singularity at
    s = 0, which the quadrature integrates exactly enough). The time

        T = int_0^1 sqrt(width^2 + y_s^2) / sqrt(2 g y) ds

    has an integrable 1 / sqrt(s) (straight curves) or s^(-2/3) (cycloid) singularity at s = 0,
    removed by s = split * tau^6 on [0, split] before Gauss-Legendre; [split, 1] is plain
    Gauss-Legendre. The value is scale * T / T_cycloid, so the optimum is scale.
    """

    def __init__(
        self,
        width: float = 2.0,
        depth: float = 1.0,
        g: float = 1.0,
        scale: float = 10.0,
        n_points: tuple[int, int] = (128, 256),
        split: float = 0.25,
    ):
        self.d, self.k = 1, 1
        self.periodic = (False,)
        self.width, self.depth, self.g, self.scale = width, depth, g, scale

        # cycloid x = r (theta - sin theta), y = r (1 - cos theta) through (width, depth)
        self.theta_end, self.radius = self.cycloid_parameters(width, depth)
        self.time_cycloid = self.theta_end * np.sqrt(self.radius / g)
        length = np.hypot(width, depth)
        self.time_straight = length * np.sqrt(2 / (g * depth))
        self.optimum = float(scale)

        # quadrature in s: s = split * tau^6 near the start, plain Gauss-Legendre after
        tau, w_tau = gauss_legendre(n_points[0], 0.0, 1.0)
        s_head, w_head = split * tau**6, w_tau * 6 * split * tau**5
        s_tail, w_tail = gauss_legendre(n_points[1], split, 1.0)
        self.s = jnp.asarray(np.concatenate([s_head, s_tail]))
        self.w = jnp.asarray(np.concatenate([w_head, w_tail]))

    @staticmethod
    def cycloid_parameters(width: float, depth: float) -> tuple[float, float]:
        """End angle and radius of the cycloid from the origin through (width, depth)."""
        from scipy.optimize import brentq

        # (theta - sin theta) / (1 - cos theta) increases from 0 to infinity on (0, 2 pi)
        ratio = lambda t: (t - np.sin(t)) / (1 - np.cos(t)) - width / depth
        theta = brentq(ratio, 1e-6, 2 * np.pi - 1e-6, xtol=1e-15, rtol=1e-15)
        return float(theta), float(depth / (1 - np.cos(theta)))

    def cycloid_depth(self, x: Float[Array, ""]) -> Float[Array, ""]:
        """Depth of the optimal cycloid at horizontal position x in [0, width], differentiable."""
        r = self.radius

        def arc(theta):
            # r (theta - sin theta), by its series where the difference cancels
            series = theta**3 / 6 - theta**5 / 120 + theta**7 / 5040
            return r * jnp.where(theta < 1e-2, series, theta - jnp.sin(theta))

        def bisect(_, bounds):
            lo, hi = bounds
            mid = (lo + hi) / 2
            below = arc(mid) < x
            return jnp.where(below, mid, lo), jnp.where(below, hi, mid)

        x0 = jax.lax.stop_gradient(x)
        lo, hi = jax.lax.fori_loop(0, 80, bisect, (jnp.zeros_like(x0), jnp.full_like(x0, self.theta_end)))
        theta = jax.lax.stop_gradient((lo + hi) / 2)
        # Newton steps carry the derivative d theta / d x = 1 / (r (1 - cos theta))
        for _ in range(2):
            theta = theta - (arc(theta) - x) / (2 * r * jnp.sin(theta / 2) ** 2)
        return 2 * r * jnp.sin(theta / 2) ** 2

    def curve(self, f: Callable[..., Float[Array, "k"]], **f_kwargs):
        """Depth y and slope dy/ds of the curve at the quadrature nodes."""

        def u_and_slope(s):
            u, du = jax.jvp(lambda s: f(2 * s - 1, **f_kwargs)[0], (s,), (jnp.ones_like(s),))
            return u, du

        u, du = jax.vmap(u_and_slope)(self.s[:, None])
        u, du = u.reshape(-1), du.reshape(-1)
        s = self.s
        # y = depth * s * exp((1 - s) u), keep the exponent finite for any u
        e = jnp.clip((1 - s) * u, -50.0, 50.0)
        y = self.depth * s * jnp.exp(e)
        dy = self.depth * jnp.exp(e) * (1 + s * (-u + (1 - s) * du))
        return y, dy

    @eqx.filter_jit
    def travel_time(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Scalar:
        """Travel time T of the curve set by u = f."""
        y, dy = self.curve(f, **f_kwargs)
        integrand = jnp.sqrt(self.width**2 + dy**2) / jnp.sqrt(2 * self.g * y)
        return jnp.sum(self.w * integrand)

    def __call__(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Scalar:
        """scale * T / T_cycloid, finite for any u: the curve never reaches the start height."""
        t = self.travel_time(f, **f_kwargs)
        return jnp.nan_to_num(self.scale * t / self.time_cycloid, nan=1e6, posinf=1e6)
