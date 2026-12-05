from typing import Callable
from jaxtyping import Float, Array, Scalar

import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np

from .brachistochrone import gauss_legendre

# Best published value of int_disk 1 / (1 + |grad h|^2) for M = 1 over concave h (not radial),
# arXiv:2511.09177 (2025), Table 2; Newton's radial body gives 1.17752.
NONRADIAL_BEST = {1.0: 1.137729313, 0.7: 1.545460647, 0.9: 1.261987252, 1.5: 0.699881606}


def newton_radial_solution(height: float) -> dict[str, float]:
    """Newton's body of height M over the unit disk, by its classical parametric form.

    A flat front disk h = M for r <= r0, then the slope p = -h'(r) >= 1 solves
    r(p) = r0 (1 + p^2)^2 / (4 p) and h(p) = M - r0 / 4 (3 / 4 (p^4 - 1) + p^2 - 1 - log p),
    with r(P) = 1 and h(P) = 0 at the rim. The resistance int 2 pi r / (1 + h'^2) dr, divided by pi,
    is r0^2 + int_1^P 2 r(p) r'(p) / (1 + p^2) dp.
    """
    from scipy.integrate import quad
    from scipy.optimize import brentq

    def drop(p):  # M as a function of the rim slope P, from r(P) = 1 and h(P) = 0
        return p / (1 + p * p) ** 2 * (0.75 * (p**4 - 1) + p * p - 1 - np.log(p))

    rim_slope = brentq(lambda p: drop(p) - height, 1 + 1e-12, 1e6, xtol=1e-15, rtol=1e-15)
    r0 = 4 * rim_slope / (1 + rim_slope**2) ** 2
    r = lambda p: r0 / 4 * (1 + p * p) ** 2 / p
    dr = lambda p: r0 / 4 * (1 + p * p) * (3 * p * p - 1) / p**2
    tail, _ = quad(lambda p: 2 * r(p) * dr(p) / (1 + p * p), 1, rim_slope, epsabs=1e-14, epsrel=1e-13)
    return dict(rim_slope=rim_slope, r0=r0, resistance=r0**2 + tail)


def newton_radial_profile(height: float, n: int = 20001) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Table (r, h, -h') of Newton's radial body, for interpolation in tests and plots."""
    sol = newton_radial_solution(height)
    r0, rim_slope = sol["r0"], sol["rim_slope"]
    p = np.linspace(1.0, rim_slope, n)
    r = r0 / 4 * (1 + p * p) ** 2 / p
    h = height - r0 / 4 * (0.75 * (p**4 - 1) + p * p - 1 - np.log(p))
    # the flat front disk, the slope jumping from 0 to 1 at r0
    r = np.concatenate([[0.0, r0 * (1 - 1e-12)], r])
    h = np.concatenate([[height, height], h])
    p = np.concatenate([[0.0, 0.0], p])
    return r, h, p


class NewtonRadial:
    """Newton's minimal resistance among radial nonincreasing profiles of height M on the unit disk.

    u: [-1, 1] -> R is read on r = (t + 1) / 2 in [0, 1] as a slope density: -h'(r) = M sigma(r) /
    int_0^1 sigma with sigma = softplus(u), so h(0) = M, h(1) = 0 and h is nonincreasing for any u
    (concavity is not imposed: Newton's body is optimal over the whole monotone class, since the
    pointwise minimizer of 2 r / (1 + p^2) + lambda p already gives a slope increasing in r).
    The value is scale * R / pi with R = int_0^1 2 pi r / (1 + h'(r)^2) dr (flat disk: scale).
    """

    def __init__(self, height: float = 1.0, scale: float = 10.0, n_points: int = 512):
        self.d, self.k = 1, 1
        self.periodic = (False,)
        self.height, self.scale = height, scale
        self.solution = newton_radial_solution(height)
        self.optimum = float(scale * self.solution["resistance"])
        r, w = gauss_legendre(n_points, 0.0, 1.0)
        self.r, self.w = jnp.asarray(r), jnp.asarray(w)

    def slope(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Float[Array, "n"]:
        """-h'(r) at the quadrature nodes."""
        u = jax.vmap(lambda r: f(2 * r - 1, **f_kwargs)[0])(self.r[:, None])
        sigma = jax.nn.softplus(u)
        return self.height * sigma / jnp.maximum(jnp.sum(self.w * sigma), 1e-300)

    @eqx.filter_jit
    def __call__(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Scalar:
        """scale * R / pi by Gauss-Legendre in r."""
        p = self.slope(f, **f_kwargs)
        return self.scale * jnp.sum(self.w * 2 * self.r / (1 + p**2))


class Newton2D:
    """Newton's minimal resistance among concave h: unit disk -> [0, M], not necessarily radial.

    The disk is the one inscribed in [-1, 1]^2. u is first squashed to v = M clip((u + 2) / 4, 0, 1)
    and h is the concave envelope of v over the quadrature nodes, computed by the discrete
    Legendre-Fenchel biconjugate on a fixed set of slopes P:

        v*(p) = max_nodes (v(y) - p . y),     h(x) = min_{p in P} (v*(p) + p . x).

    h is concave (a minimum of planes), lies in [0, M] (P contains 0 and h >= v >= 0 on the nodes),
    and its gradient at a node is the minimizing p. So every u gives an admissible body, a
    polyhedral one with slopes in P, of the class of Buttazzo-Kawohl / Brock-Ferone-Kawohl, where
    the single-impact condition holds by concavity. The resistance int_disk 1 / (1 + |grad h|^2)
    is a weighted midpoint rule on an n x n grid, the weights being the cell areas inside the disk.
    The value is scale * resistance / pi. optimum is unknown; reference holds the best published
    non-radial value (arXiv:2511.09177, M = 1) on the same scale, and radial Newton's.
    """

    def __init__(
        self,
        height: float = 1.0,
        scale: float = 10.0,
        n_grid: int = 96,
        max_slope: float = 4.0,
        n_radii: int = 24,
        n_angles: int = 48,
        supersample: int = 16,
    ):
        self.d, self.k = 2, 1
        self.periodic = (False, False)
        self.height, self.scale = height, scale
        self.optimum = None
        if height in NONRADIAL_BEST:
            self.reference = float(scale * NONRADIAL_BEST[height] / np.pi)
        else:
            self.reference = None
        self.radial_reference = float(scale * newton_radial_solution(height)["resistance"])

        # cell centers and the fraction of each cell inside the unit disk, by supersampling
        h = 2.0 / n_grid
        centers = -1 + h * (np.arange(n_grid) + 0.5)
        sub = (np.arange(supersample) + 0.5) / supersample - 0.5
        cx = centers[:, None] + h * sub[None, :]  # (n_grid, supersample)
        inside = cx[:, None, :, None] ** 2 + cx[None, :, None, :] ** 2 < 1
        fraction = inside.mean(axis=(2, 3))
        xx, yy = np.meshgrid(centers, centers, indexing="ij")
        keep = fraction > 0
        self.x = jnp.asarray(np.stack([xx[keep], yy[keep]], axis=-1))
        # rescaled so the weights add up to the disk area pi exactly
        weights = fraction[keep] * h * h
        self.w = jnp.asarray(weights * np.pi / weights.sum())

        # slopes: a polar grid with the origin, so flat tops are exact
        radii = np.linspace(0, max_slope, n_radii + 1)[1:]
        angles = 2 * np.pi * np.arange(n_angles) / n_angles
        p = np.stack([np.outer(radii, np.cos(angles)).ravel(), np.outer(radii, np.sin(angles)).ravel()], -1)
        self.p = jnp.asarray(np.concatenate([np.zeros((1, 2)), p]))

    def body(self, f: Callable[..., Float[Array, "k"]], **f_kwargs):
        """Height h and gradient of the concave body at the quadrature nodes."""
        return _concave_body(f, f_kwargs, self.x, self.p, self.height)

    def __call__(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Scalar:
        """scale * int_disk 1 / (1 + |grad h|^2) / pi."""
        return _resistance_2d(f, f_kwargs, self.x, self.p, self.w, self.height, self.scale)


# the grids are arguments, not closed-over constants, so XLA does not try to constant-fold the
# (nodes x slopes) products when the candidate is a closure without traced parameters
@eqx.filter_jit
def _concave_body(f, f_kwargs, x, p, height):
    u = jax.vmap(lambda x: f(x, **f_kwargs)[0])(x)
    v = height * jnp.clip((u + 2) / 4, 0.0, 1.0)
    v = jnp.where(jnp.isfinite(v), v, 0.0)
    px = x @ p.T  # (nodes, slopes)
    conjugate = jnp.max(v[:, None] - px, axis=0)  # v*(p)
    planes = conjugate[None, :] + px
    # among planes tied up to rounding at a node, take the flattest (the conservative choice)
    tie_break = 1e-10 * height * jnp.sum(p**2, axis=-1)
    active = jnp.argmin(planes + tie_break, axis=1)
    return conjugate[active] + jnp.sum(x * p[active], axis=-1), p[active]


@eqx.filter_jit
def _resistance_2d(f, f_kwargs, x, p, w, height, scale):
    _, grad = _concave_body(f, f_kwargs, x, p, height)
    return scale * jnp.sum(w / (1 + jnp.sum(grad**2, axis=-1))) / jnp.pi
