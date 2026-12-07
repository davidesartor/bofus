import dataclasses
from types import GenericAlias
from typing import Self
from jaxtyping import Array, Float, Key

import numpy as np
import jax
import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import erf

from . import utils

# (lo, hi) of the input box, of the squared lengthscales and of the amplitudes
XRange = tuple[float | Float[Array, "d"], float | Float[Array, "d"]]
LRange = tuple[float | Float[Array, "d"], float | Float[Array, "d"]]
ARange = tuple[float | Float[Array, ""], float | Float[Array, ""]]


def default_l_range(
    d: int, x_range: XRange, l_range: LRange | tuple[None, None] = (None, None)
) -> LRange:
    """Squared lengthscale bounds, None defaulting to 1e-3 w^2 and d w^2 for the largest box
    half-width w (the coverage lengthscale of the prior grows linearly with d)."""
    lo, hi = x_range
    w2 = float(np.max((np.asarray(hi) - np.asarray(lo)) / 2) ** 2)
    l_min = 1e-3 * w2 if l_range[0] is None else l_range[0]
    l_max = d * w2 if l_range[1] is None else l_range[1]
    return l_min, l_max


def static_range(x_range: XRange) -> tuple:
    """(lo, hi) as python floats, or tuples of floats per dimension: hashable, static."""

    def static(v) -> float | tuple[float, ...]:
        v = np.asarray(v, dtype=float)
        return float(v) if v.ndim == 0 else tuple(float(t) for t in v.ravel())

    lo, hi = x_range
    return static(lo), static(hi)


def static_periodic(periodic) -> tuple[bool, ...] | None:
    return None if periodic is None else tuple(bool(p) for p in periodic)


class RBFMixture(eqx.Module):
    """RBF mixture f = sum_i a_i prod_j phi(x_j - x_ij; l_ij) on the box x_range, wrapping
    on the periodic dimensions. l, x and a are array leaves (any leading batch shape *b, so
    jax.tree.map indexes batches); x_range and periodic are static.
    """

    l: Float[Array, "*b m d"]
    x: Float[Array, "*b m d"]
    a: Float[Array, "*b m"]
    x_range: XRange = eqx.field(static=True, default=(-1.0, 1.0), converter=static_range)
    periodic: tuple[bool, ...] | None = eqx.field(static=True, default=None, converter=static_periodic)

    @classmethod
    def __class_getitem__(cls, shape: str) -> GenericAlias:
        """Shape annotation RBFMixture["*b m d"], documentation only."""
        return GenericAlias(cls, shape)

    def replace(self, **changes) -> Self:
        """A copy with some fields replaced, e.g. f.replace(a=...)."""
        return dataclasses.replace(self, **changes)

    @eqx.filter_jit
    def __call__(self, x: Float[Array, "d"]) -> Float[Array, "*b"]:
        """Evaluate f at a single point x, vmap for more. Periodic dimensions wrap."""
        rbfs = jnp.exp(log_rbf(x - self.x, self.l, self.x_range, self.periodic))
        return jnp.sum(self.a * rbfs, axis=-1)

    @classmethod
    def sample(
        cls,
        key: Key,
        shape: tuple[int, ...],
        x_range: XRange = (-1.0, 1.0),
        l_range: LRange | tuple[None, None] = (None, None),
        a_range: ARange = (-3.0, 3.0),
        sigma0: float = 1.0,
        coverage: float = 1.0,
        periodic: tuple[bool, ...] | None = None,
    ) -> Self:
        """Draw iid mixtures of shape (*b, m, d) on the box x_range (wrapping on the periodic
        dims) from the prior, then clip l and a to their ranges (l_range entries None default
        as in default_l_range).
        log l_j / w_j^2 ~ N(median, sigma0^2 / d) for half-widths w, the median solved so the atoms fill
        coverage of the box (m + 1) E[phi^2] = coverage. Amplitudes make the box mean of Var f(x) 1
        before clipping. Periodic dims use the energy of the wrapped atom (the sum of its images).
        """
        *b, m, d = shape
        l_range = default_l_range(d, x_range, l_range)
        lo, hi = (jnp.asarray(v, float) for v in x_range)
        half_width = (hi - lo) / 2
        key_l, key_x, key_a = jr.split(key, 3)
        sigma = sigma0 / np.sqrt(d)
        n_periodic = 0 if periodic is None else int(np.sum(periodic))

        def log_energy(log_median: Float[Array, "s"]) -> Float[Array, "s"]:
            """log E[phi^2] over the box and the log-normal l, depends only on r = l / w^2 per
            dimension: the sum over dimensions of each one's log energy."""
            z = jnp.linspace(-6.0, 6.0, 512)
            weights = jax.nn.softmax(-0.5 * z**2)
            r = jnp.exp(log_median[:, None] + sigma * z)

            # bounded: phi^2 = exp(-u^2 / r) averaged over the offset u of two uniform points,
            # density (2 - |u|) / 4
            flat = jnp.sqrt(jnp.pi * r) * erf(2 / jnp.sqrt(r))
            ramp = 0.5 * r * jnp.expm1(-4 / r)
            bounded = (flat + ramp) / 2

            # periodic (period 2): the wrapped atom psi(u) = sum_k phi(u + 2k) squared, averaged
            # over a uniform offset on the circle: sqrt(pi r) / 2 sum_j exp(-j^2 / r), or by
            # Poisson summation (pi r / 2) sum_n exp(-pi^2 n^2 r); each series where it is short
            j = jnp.arange(-4.0, 5.0)
            narrow = r < 1.0
            r_images, r_harmonics = jnp.where(narrow, r, 1.0), jnp.where(narrow, 1.0, r)
            images = jnp.sqrt(jnp.pi * r_images) / 2 * jnp.sum(jnp.exp(-(j**2) / r_images[..., None]), -1)
            harmonics = jnp.pi * r_harmonics / 2 * jnp.sum(jnp.exp(-(jnp.pi**2) * j**2 * r_harmonics[..., None]), -1)
            wrapped = jnp.where(narrow, images, harmonics)

            return (d - n_periodic) * jnp.log(bounded @ weights) + n_periodic * jnp.log(wrapped @ weights)

        # coverage median interpolated over a wide range of candidate medians
        candidates = jnp.linspace(-20.0, 10.0, 512)
        log_target = jnp.log(coverage / (m + 1))
        log_median = jnp.interp(log_target, log_energy(candidates), candidates)

        # at the median m E[phi^2] = m coverage / (m + 1), the amplitude variance is its inverse
        l = half_width**2 * jnp.exp(log_median + sigma * jr.normal(key_l, shape))
        x = jr.uniform(key_x, shape, minval=lo, maxval=hi)
        a = jr.normal(key_a, (*b, m)) * jnp.sqrt((m + 1) / (m * coverage))
        return cls(l.clip(*l_range), x, a.clip(*a_range), x_range, periodic)


def log_rbf(
    x: Float[Array, "... d"],
    l: Float[Array, "... d"],
    x_range: XRange,
    periodic: tuple[bool, ...] | None = None,
    expansion_terms: int = 3,
) -> Float[Array, "..."]:
    """log prod_j exp(-0.5 * x_j^2 / l_j), repeated with period hi_j - lo_j on periodic dims.
    Chooses the periodic evaluation path such that the error is below ~exp(-pi (terms + 1/2)^2).
    """
    if periodic is None or not any(periodic):
        return -0.5 * jnp.sum(x**2 / l, axis=-1)

    # only the dimensions that wrap pay for the periodic series
    wraps = np.asarray(periodic)
    line = -0.5 * jnp.sum(x[..., ~wraps] ** 2 / l[..., ~wraps], axis=-1)
    l, x = l[..., wraps], x[..., wraps]
    lo, hi = (jnp.asarray(v, float) for v in x_range)
    period = jnp.broadcast_to(hi - lo, wraps.shape)[wraps]

    # angle in [-pi, pi] and angular variance on the circle, each path sanitized for the other
    theta = 2 * jnp.pi * x / period
    theta = theta - 2 * jnp.pi * jnp.round(theta / (2 * jnp.pi))
    s = (2 * jnp.pi / period) ** 2 * l
    narrow = s < 2 * jnp.pi
    s_images, s_harmonics = jnp.where(narrow, s, 1.0), jnp.where(narrow, 2 * jnp.pi, s)

    # narrow atoms: nearest images, error ~exp(-2 pi^2 (terms + 1/2)^2 / s). Relative to the
    # central one, image +-n weighs e_n = exp(-2 pi n (pi n +- theta) / s) <= 1, built by the
    # recurrence e_n = e_(n-1) r a^(2(n-1)) from three exponentials
    a = jnp.exp(-2 * jnp.pi**2 / s_images)
    images = jnp.ones_like(theta)
    for r in (jnp.exp(-2 * jnp.pi * (jnp.pi + theta) / s_images), jnp.exp(-2 * jnp.pi * (jnp.pi - theta) / s_images)):
        e, step = jnp.ones_like(theta), r
        for _ in range(expansion_terms):
            e = e * step
            images = images + e
            step = step * a**2
    images = -0.5 * theta**2 / s_images + jnp.log(images)

    # wide atoms: Poisson dual Fourier series, error ~exp(-(terms + 1)^2 s / 2); its terms
    # q^(n^2) cos(n theta) by the same recurrence and Chebyshev's cos((n + 1) theta)
    q = jnp.exp(-0.5 * s_harmonics)
    cos1 = jnp.cos(theta)
    c_prev, c, w, step = jnp.ones_like(theta), cos1, q, q**3
    harmonics = jnp.ones_like(theta)
    for _ in range(expansion_terms):
        harmonics = harmonics + 2 * w * c
        c_prev, c = c, 2 * cos1 * c - c_prev
        w, step = w * step, step * q**2
    harmonics = 0.5 * jnp.log(s_harmonics / (2 * jnp.pi)) + jnp.log(harmonics)

    circle = jnp.where(narrow, images, harmonics)
    return line + jnp.sum(circle, axis=-1)


def check_same_domain(f1: RBFMixture, f2: RBFMixture) -> tuple[XRange, tuple[bool, ...] | None]:
    if (f1.x_range, f1.periodic) != (f2.x_range, f2.periodic):
        raise ValueError(
            f"functions on different domains: {f1.x_range, f1.periodic} and {f2.x_range, f2.periodic}"
        )
    return f1.x_range, f1.periodic


@eqx.filter_jit
def inner(
    f1: RBFMixture["*b m1 d"],
    f2: RBFMixture["*b m2 d"],
    l0: Float[Array, "d"] | None,
) -> Float[Array, "*b"]:
    """Inner product in the rkhs of phi(.; l0) on the functions' box, in L2 if l0 is None.
    RBF are analytic, so the rkhs inner product on the box is an isometry of the one on the line.
    See Steinwart, Hush, Scovel 2006, https://doi.org/10.1109/TIT.2006.881713
    The L2 inner product is scaled by 1 / sqrt(2 pi) per dimension.
    """
    TINY = utils.tiny(f1.x.dtype)
    x_range, periodic = check_same_domain(f1, f2)
    lo, hi = (jnp.asarray(v, float) for v in x_range)

    # atom pairs on (*b, m, n, d)
    l1, x1 = f1.l[..., :, None, :], f1.x[..., :, None, :]
    l2, x2 = f2.l[..., None, :, :], f2.x[..., None, :, :]
    wraps = np.zeros(f1.x.shape[-1], bool) if periodic is None else np.asarray(periodic)

    if l0 is None:  # L2 inner product, scaled by 1 / sqrt(2 pi)^d
        # box dimensions keep only the mass of each atom product N(mu, s) inside [lo, hi]
        ls = l1 + l2
        mu = (l2 * x1 + l1 * x2) / ls
        root_2s = jnp.sqrt(2.0 * l1 * l2 / ls)
        mass = 0.5 * (erf((hi - mu) / root_2s) - erf((lo - mu) / root_2s))
        mass = jnp.maximum(mass, TINY)  # finite log for atoms off the box
        # per-atom logs, one log per atom pair for the shared lengthscales
        log_scale = 0.5 * (jnp.sum(jnp.log(l1), -1) + jnp.sum(jnp.log(l2), -1) - jnp.log(jnp.prod(ls, -1)))
        log_scale = log_scale + jnp.sum(jnp.where(wraps, 0.0, jnp.log(mass)), -1)
        valid = True
    else:
        # deconvolved atom variances, patched where an atom does not fit the ambient rkhs
        v1 = l1 - l0 / 2
        v2 = l2 - l0 / 2
        valid = jnp.all((v1 > 0.0) & (v2 > 0.0), axis=(-3, -2, -1))
        ls = jnp.where(v1 > 0.0, v1, 1.0) + jnp.where(v2 > 0.0, v2, 1.0)
        # sum_j log(l1 l2 / (l0 ls)) / 2 with per-atom logs and one log per atom pair
        log_l = jnp.sum(jnp.log(l1), -1) + jnp.sum(jnp.log(l2), -1) - jnp.sum(jnp.log(l0))
        log_scale = 0.5 * (log_l - jnp.log(jnp.prod(ls, -1)))

    # inner kernel matrix, infinite if any atom falls outside the ambient rkhs
    K = jnp.exp(log_scale + log_rbf(x1 - x2, ls, x_range, periodic))
    k = jnp.einsum("...ij,...i,...j->...", K, f1.a, f2.a)
    return jnp.where(valid, k, jnp.inf)


@eqx.filter_jit
def distance(
    f1: RBFMixture["*b m1 d"],
    f2: RBFMixture["*b m2 d"],
    l0: Float[Array, "d"] | None,
) -> Float[Array, "*b"]:
    """Distance between RBF mixtures in the rkhs of phi(.; l0), in L2 on the box if l0 is None."""
    norms = inner(f1, f1, l0) + inner(f2, f2, l0)
    d2 = norms - 2.0 * inner(f1, f2, l0)
    is_undefined = jnp.isinf(d2) | jnp.isnan(d2)  # inf - inf gives nan
    d2 = jnp.where(is_undefined, jnp.inf, d2)
    return utils.safe_sqrt(d2)


@eqx.filter_jit
def pairwise_squared_distance(
    l0: Float[Array, "d"] | None,
    f1: RBFMixture["n1 o m d"],
    f2: RBFMixture["n2 o m d"] | None = None,
) -> Float[Array, "n1 n2 o"]:
    """Squared distances between two sets of functions, per output, in the rkhs of ambient
    lengthscale l0 (in L2 on the box if l0 is None); f2 None compares f1 with itself."""
    same = f2 is None
    f2 = f1 if f2 is None else f2
    f1 = jax.tree.map(lambda z: z[:, None], f1)
    f2 = jax.tree.map(lambda z: z[None, :], f2)
    d2 = distance(f1, f2, l0) ** 2
    if same:  # floating point does not cancel exactly on the diagonal
        d2 = jnp.where(jnp.eye(len(d2), dtype=bool)[..., None], 0.0, d2)
    return d2
