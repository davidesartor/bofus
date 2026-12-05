"""Catenary problems: a hanging chain of fixed length and a soap film between two coaxial rings.

Both act on graphs over x in [-1, 1] built from the candidate u by a fixed transform, and integrate
with Gauss-Legendre quadrature fine enough for the narrowest prior atoms. See README_classical.md.
"""

from typing import Callable
from jaxtyping import Float, Array, Scalar

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
from scipy.optimize import brentq


def boundary_free(f: Callable, x: Float[Array, "n"], f_kwargs: dict) -> tuple[Float[Array, "n"], ...]:
    """v = u - (linear interpolant of u(-1), u(1)) and v', so v(-1) = v(1) = 0 for any u."""
    u = lambda t: f(t[None], **f_kwargs)[0]
    value, slope = jax.vmap(jax.value_and_grad(u))(x)
    lo, hi = u(jnp.array(-1.0)), u(jnp.array(1.0))
    return value - (lo * (1 - x) + hi * (1 + x)) / 2, slope - (hi - lo) / 2


def catenary_parameter(half_span: float, length: float) -> float:
    """a with 2 a sinh(half_span / a) = length, the catenary y = a cosh(x / a) + C."""
    g = lambda a: 2 * a * np.sinh(half_span / a) - length
    return brentq(g, half_span / 50, 1e3 * length)


class HangingChain:
    """Potential energy int y ds of a chain of length L hung from (-1, 0) and (1, 0).

    The chain is the graph y = c v(x), with v = u minus the chord of its endpoint values (so
    y(+-1) = 0) and c >= 0 the unique scale giving arclength L: the length int sqrt(1 + c^2 v'^2)
    increases from 2 to infinity in c, found by bisection on log c. Every graph of length L with
    the endpoints fixed is reachable (u = y gives c = 1), including the catenary, the minimiser.
    """

    def __init__(self, length: float = 3.0, n_quad: int = 1024, n_bisect: int = 80):
        self.d, self.k = 1, 1
        self.length = length
        a = catenary_parameter(1.0, length)
        self.a, self.C = a, -a * np.cosh(1 / a)
        # int (a cosh(x/a) + C) cosh(x/a) dx over [-1, 1]
        self.optimum = float(a * (1 + a / 2 * np.sinh(2 / a)) + self.C * length)
        x, w = np.polynomial.legendre.leggauss(n_quad)
        self.x, self.w = jnp.asarray(x), jnp.asarray(w)
        self.n_bisect = n_bisect

    def catenary(self, x, **_):
        """The minimiser as a candidate (u = y)."""
        return (self.a * jnp.cosh(x / self.a) + self.C)

    @eqx.filter_jit
    def __call__(self, f: Callable[..., Float[Array, "1"]], **f_kwargs) -> Scalar:
        v, dv = boundary_free(f, self.x, f_kwargs)
        length = lambda log_c: self.w @ jnp.sqrt(1 + jnp.exp(2 * log_c) * dv**2)

        def bisect(bounds, _):
            lo, hi = bounds
            mid = (lo + hi) / 2
            too_long = length(mid) > self.length
            return (jnp.where(too_long, lo, mid), jnp.where(too_long, mid, hi)), None

        # log c in [-20, 20]: a flat v (length 2 < L for every c) ends at c = e^20, still finite
        (lo, hi), _ = jax.lax.scan(bisect, (jnp.array(-20.0), jnp.array(20.0)), None, self.n_bisect)
        c = jnp.exp((lo + hi) / 2)
        return self.w @ (c * v * jnp.sqrt(1 + c**2 * dv**2))


def catenoid_parameters(h: float, R: float = 1.0) -> list[float]:
    """The neck parameters a of the catenoids a cosh(x / a) through rings (+-h, R), widest first."""
    g = lambda a: a * np.cosh(h / a) - R
    # a cosh(h / a) is minimal at t = h / a with t tanh t = 1
    t_star = brentq(lambda t: t * np.tanh(t) - 1, 0.5, 2.0)
    a_star = h / t_star
    if g(a_star) > 0:
        return []
    return [brentq(g, a_star, 10 * R), brentq(g, h / 50, a_star)]


def catenoid_area(a: float, h: float) -> float:
    """Area of the catenoid a cosh(x / a) on [-h, h]."""
    return float(np.pi * a * (2 * h + a * np.sinh(2 * h / a)))


class SoapFilm:
    """Area of the surface of revolution of r(x) >= 0 spanning two rings of radius R at x = +-h,
    in units of the area pi R^2 of one ring's disk.

    The profile is r = R max(0, 1 + v(x / h) / 2) with v = u minus the chord of its endpoint values,
    so r(+-h) = R by construction. Where r = 0 the film has pinched: each part attached to a ring
    closes on the axis as a cap (area at least pi R^2, the disk), and the parts on the axis have no
    area. The area 2 pi int r sqrt(1 + r'^2) dx is continuous in u and its infimum is the minimum of
    the stable catenoid (when it exists, h / R < 0.6627) and the Goldschmidt solution, the two ring
    disks of total area 2 pi R^2, approached by caps flattening onto the disks (vertical walls).
    The catenoid is the global minimiser for h / R < 0.5277 and only a local one above.
    """

    def __init__(self, h: float = 0.4, R: float = 1.0, n_quad: int = 1024):
        self.d, self.k = 1, 1
        self.h, self.R = h, R
        catenoids = catenoid_parameters(h, R)
        self.catenoid_a = catenoids[0] if catenoids else None
        goldschmidt = 2 * np.pi * R**2
        stable = catenoid_area(catenoids[0], h) if catenoids else np.inf
        self.catenoid_value = stable / (np.pi * R**2)
        self.optimum = float(min(stable, goldschmidt) / (np.pi * R**2))
        x, w = np.polynomial.legendre.leggauss(n_quad)
        self.x, self.w = jnp.asarray(x), jnp.asarray(w)

    def catenoid(self, x, **_):
        """The stable catenoid as a candidate, u = 2 (r / R - 1)."""
        return 2 * (self.catenoid_a * jnp.cosh(self.h * x / self.catenoid_a) / self.R - 1)

    @eqx.filter_jit
    def __call__(self, f: Callable[..., Float[Array, "1"]], **f_kwargs) -> Scalar:
        v, dv = boundary_free(f, self.x, f_kwargs)
        v, dv = v / 2, dv / 2  # halved: prior draws then pinch about as often as not
        open_ = 1 + v > 0
        r = self.R * jnp.where(open_, 1 + v, 0.0)
        dr = jnp.where(open_, self.R * dv / self.h, 0.0)  # d/dx of r(x / h)
        area = 2 * jnp.pi * self.h * (self.w @ (r * jnp.sqrt(1 + dr**2)))
        return area / (jnp.pi * self.R**2)
