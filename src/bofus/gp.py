"""The GP surrogate: a replica of off-the-shelf BoTorch 0.18 (SingleTaskGP, fit_gpytorch_mll).

- y standardized (mean, unbiased std); constant mean; Gaussian likelihood;
- RBF kernel exp(-0.5 sum_j F_j / ls_j^2) on squared feature differences F, no output scale;
- priors: ls ~ LogNormal(sqrt(2) + log(D) / 2, sqrt(3)), ls >= 0.025 (Hvarfner et al. 2024);
  noise ~ LogNormal(-4, 1), noise >= 1e-4; MAP by L-BFGS-B from the prior modes.

tests/bofus/test_botorch_replica.py checks every piece against BoTorch. Observations padded
with nan values drop out everywhere, so buffers can grow in powers of two.
"""

from math import log, sqrt
from typing import NamedTuple, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import vlse.optim
from jax.scipy.linalg import cho_solve, cholesky
from jaxtyping import Array, Bool, Float, Scalar

from . import rkhs, utils

LS_MIN, NOISE_MIN = 2.5e-2, 1e-4
NOISE_PRIOR = (-4.0, 1.0)


class Hyper(NamedTuple):
    ls: Float[Array, "D"]  # one lengthscale per feature
    mean: Scalar  # constant mean
    noise: Scalar  # Gaussian noise variance


def lognormal_logpdf(x, loc, scale):
    return -jnp.log(x * scale * jnp.sqrt(2 * jnp.pi)) - 0.5 * jnp.square((jnp.log(x) - loc) / scale)


def ls_prior(D: int) -> tuple[float, float]:
    """BoTorch's dimension-scaled lengthscale prior (loc, scale) for D features."""
    return sqrt(2) + log(D) / 2, sqrt(3)


def kernel(F: Float[Array, "n1 n2 D"], ls: Float[Array, "D"]) -> Float[Array, "n1 n2"]:
    return jnp.exp(-0.5 * jnp.sum(F / jnp.square(ls), axis=-1))


def standardize(y: Float[Array, "n"]) -> tuple[Float[Array, "n"], Scalar, Scalar]:
    """BoTorch Standardize: mean and unbiased std, std 1 for a single or constant y.
    Non-finite entries mark padding (or failed evaluations) and are left out.
    """
    mask = jnp.isfinite(y)
    n = mask.sum()
    mu = jnp.sum(jnp.where(mask, y, 0.0)) / n
    var = jnp.sum(jnp.where(mask, jnp.square(y - mu), 0.0)) / jnp.maximum(n - 1, 1)
    sd = jnp.where((n > 1) & (jnp.sqrt(var) >= 1e-8), jnp.sqrt(var), 1.0)
    return (y - mu) / sd, mu, sd


def covariance(h: Hyper, F: Float[Array, "n n D"], mask: Bool[Array, "n"]) -> Float[Array, "n n"]:
    """Noisy training covariance, padded rows and columns replaced by an identity block."""
    K = kernel(F, h.ls) + h.noise * jnp.eye(len(mask))
    return utils.mask_covariance(K, mask)


def neg_log_posterior(h: Hyper, F: Float[Array, "n n D"], y: Float[Array, "n"]) -> Scalar:
    """-(exact marginal log likelihood + log priors) / n, as gpytorch's ExactMarginalLogLikelihood.
    Non-finite entries of y mark padding and drop out.
    """
    mask = jnp.isfinite(y)
    n, D = mask.sum(), F.shape[-1]
    L = cholesky(covariance(h, F, mask), lower=True)
    r = jnp.where(mask, y - h.mean, 0.0)
    alpha = cho_solve((L, True), r)
    mll = -0.5 * r @ alpha - jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * n * jnp.log(2 * jnp.pi)
    log_prior = jnp.sum(lognormal_logpdf(h.ls, *ls_prior(D))) + lognormal_logpdf(h.noise, *NOISE_PRIOR)
    return -(mll + log_prior) / n


def fit(F: Float[Array, "n n D"], y: Float[Array, "n"]) -> Hyper:
    """MAP fit from the prior modes, L-BFGS-B with BoTorch's lower bounds."""
    D = F.shape[-1]
    loc, scale = ls_prior(D)
    start = Hyper(
        jnp.full(D, jnp.exp(loc - scale**2)),
        jnp.asarray(0.0),
        jnp.exp(NOISE_PRIOR[0] - NOISE_PRIOR[1] ** 2),
    )
    lo = Hyper(jnp.full(D, LS_MIN), jnp.asarray(-jnp.inf), jnp.asarray(NOISE_MIN))
    hi = Hyper(jnp.full(D, jnp.inf), jnp.asarray(jnp.inf), jnp.asarray(jnp.inf))
    result = vlse.optim.minimise(neg_log_posterior, start, bounds=(lo, hi), args=(F, y), max_iterations=200)
    return result.x


class Posterior(NamedTuple):
    h: Hyper
    L: Float[Array, "n n"]  # Cholesky factor of the masked training covariance
    alpha: Float[Array, "n"]  # its solve with the centred observations
    mask: Bool[Array, "n"]  # observed (not padded) entries

    @staticmethod
    def condition(h: Hyper, F: Float[Array, "n n D"], y: Float[Array, "n"]) -> "Posterior":
        mask = jnp.isfinite(y)
        L = cholesky(covariance(h, F, mask), lower=True)
        alpha = cho_solve((L, True), jnp.where(mask, y - h.mean, 0.0))
        return Posterior(h, L, alpha, mask)

    def predict(self, Fq: Float[Array, "n 1 D"]) -> tuple[Scalar, Scalar]:
        """Noiseless posterior mean and variance at one query, from its features to the data."""
        kq = kernel(Fq, self.h.ls)[:, 0] * self.mask
        v = cho_solve((self.L, True), kq)
        mean = self.h.mean + kq @ self.alpha
        var = jnp.maximum(1.0 - kq @ v, 1e-12)
        return mean, var


@eqx.filter_jit
def pairwise_squared_distance(
    l0: Float[Array, "d"] | None,
    x_range: rkhs.XRange,
    f1: rkhs.RBFMixture["n1 o m d"],
    f2: Optional[rkhs.RBFMixture["n2 o m d"]] = None,
    periodic: tuple[bool, ...] | None = None,
) -> Float[Array, "n1 n2 o"]:
    """Squared distances between two sets of functions, per output.
    Distances live in the rkhs of ambient lengthscale l0, in L2 on the box if l0 is None.
    """
    should_fill_diag = f2 is None
    f2 = f1 if f2 is None else f2

    f1 = jax.tree.map(lambda z: z[:, None], f1)
    f2 = jax.tree.map(lambda z: z[None, :], f2)
    d2 = rkhs.distance(f1, f2, l0, x_range, periodic) ** 2

    # floating point arithmetic is not guaranteed to cancel out
    if should_fill_diag:
        I = jnp.eye(len(d2), dtype=bool)[..., None]
        d2 = jnp.where(I, 0.0, d2)
    return d2
