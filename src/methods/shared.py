"""The shared BO loop for the 2x2 design, replicating off-the-shelf BoTorch in JAX.

Only two things vary between the four cells:
- representation: "fixed" (amplitudes of a fixed RBF basis, evaluation.fixed_basis) or
  "free" (every atom's log squared lengthscale, center and amplitude);
- geometry: "ard" (BoTorch's ARD kernel on the normalized parameter vector) or
  "rkhs" / "l2" (the same kernel on function-space distances, one lengthscale per output).

Everything else follows BoTorch 0.18 defaults (SingleTaskGP, fit_gpytorch_mll, analytic
LogExpectedImprovement, optimize_acqf), see tests/test_shared_loop.py for the cross-check:
- y standardized (mean, unbiased std); constant mean; Gaussian likelihood;
- RBF kernel exp(-0.5 sum_j d_j^2 / ls_j^2), no output scale;
- priors: ls ~ LogNormal(sqrt(2) + log(D) / 2, sqrt(3)), ls >= 0.025 (Hvarfner et al. 2024);
  noise ~ LogNormal(-4, 1), noise >= 1e-4; MAP by L-BFGS-B from the prior modes;
- LogEI on the noiseless posterior with best_f = best observed (standardized) value;
- acquisition: raw_samples uniform draws, num_restarts starts by Boltzmann selection
  (eta = 1, argmax kept), L-BFGS-B from each, best result;
- initial design: n_init uniform draws in the parameter box.

Function-space features: per output o, the squared distance between candidates is divided
by its mean over a fixed reference set of uniform parameter draws, times 1/6, so each
output distance has the scale of one unit-interval coordinate (E[(u - v)^2] = 1/6 for
u, v ~ U(0, 1)); D is then the number of outputs. This is our choice: BoTorch has no
function-space kernel.
"""

from math import log, sqrt
from typing import Callable, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import vlse.optim
from jax.scipy.linalg import cho_solve, cholesky
from jaxtyping import Array, Float, Key, Scalar

from bofus import acquisition, gp, rkhs, utils
from evaluation import Oracle, Problem, fixed_basis, register
from evaluation.design import A_RANGE, l_range

LS_MIN, NOISE_MIN = 2.5e-2, 1e-4
NOISE_PRIOR = (-4.0, 1.0)


# ---------------------------------------------------------------------------------------------
# region Representations: a flat parameter vector in a box -> a candidate function


class Representation(NamedTuple):
    lo: Float[Array, "p"]
    hi: Float[Array, "p"]
    to_function: Callable[[Float[Array, "p"]], rkhs.RBFMixture]


def fixed_representation(key: Key, problem: Problem, m: int) -> Representation:
    basis = fixed_basis(key, problem, m)
    shape = (problem.k, m)
    p = problem.k * m
    lo, hi = jnp.full(p, A_RANGE[0]), jnp.full(p, A_RANGE[1])
    return Representation(lo, hi, lambda z: basis.mixture(z.reshape(shape)))


def free_representation(problem: Problem, m: int) -> Representation:
    k, d = problem.k, problem.d
    l_lo, l_hi = l_range(problem)
    x_lo, x_hi = problem.x_range
    n_l = n_x = k * m * d

    def to_function(z):
        log_l, x, a = z[:n_l], z[n_l : n_l + n_x], z[n_l + n_x :]
        return rkhs.RBFMixture(
            jnp.exp(log_l).reshape(k, m, d), x.reshape(k, m, d), a.reshape(k, m)
        )

    lo = jnp.concatenate([jnp.full(n_l, log(l_lo)), jnp.full(n_x, x_lo), jnp.full(k * m, A_RANGE[0])])
    hi = jnp.concatenate([jnp.full(n_l, log(l_hi)), jnp.full(n_x, x_hi), jnp.full(k * m, A_RANGE[1])])
    return Representation(lo, hi, to_function)


# ---------------------------------------------------------------------------------------------
# region Geometries: squared feature differences between two batches of parameter vectors


def ard_features(rep: Representation) -> Callable:
    """Per-coordinate squared differences of parameters normalized to the unit cube."""

    def features(z1, z2):
        u1 = (z1 - rep.lo) / (rep.hi - rep.lo)
        u2 = (z2 - rep.lo) / (rep.hi - rep.lo)
        return jnp.square(u1[:, None, :] - u2[None, :, :])

    return features


def function_features(
    key: Key, rep: Representation, problem: Problem, geometry: str, n_reference: int = 64
) -> Callable:
    """Per-output squared function distances, scaled to one unit-interval coordinate."""
    l0 = None
    if geometry == "rkhs":  # the ambient lengthscale of `ours`: the smallest atom lengthscale
        l0 = jnp.full(problem.d, l_range(problem)[0])

    def raw(z1, z2):
        f1 = jax.vmap(rep.to_function)(z1)
        f2 = jax.vmap(rep.to_function)(z2)
        return gp.pairwise_squared_distance(l0, problem.x_range, f1, f2, problem.periodic)

    reference = jr.uniform(key, (n_reference, len(rep.lo)), minval=rep.lo, maxval=rep.hi)
    d2 = raw(reference, reference)
    off_diagonal = ~jnp.eye(n_reference, dtype=bool)[..., None]
    scale = jnp.mean(d2, axis=(0, 1), where=off_diagonal & jnp.isfinite(d2)) * 6.0

    return lambda z1, z2: raw(z1, z2) / scale


# ---------------------------------------------------------------------------------------------
# region BoTorch-spec GP


class Hyper(NamedTuple):
    ls: Float[Array, "D"]
    mean: Scalar
    noise: Scalar


def lognormal_logpdf(x, loc, scale):
    return -jnp.log(x * scale * jnp.sqrt(2 * jnp.pi)) - 0.5 * jnp.square((jnp.log(x) - loc) / scale)


def ls_prior(D: int) -> tuple[float, float]:
    return sqrt(2) + log(D) / 2, sqrt(3)


def kernel(F: Float[Array, "n1 n2 D"], ls: Float[Array, "D"]) -> Float[Array, "n1 n2"]:
    return jnp.exp(-0.5 * jnp.sum(F / jnp.square(ls), axis=-1))


def standardize(y: Float[Array, "n"]) -> tuple[Float[Array, "n"], Scalar, Scalar]:
    """BoTorch Standardize: mean and unbiased std, std 1 for a single or constant y.
    nan entries mark padding and stay nan.
    """
    mask = jnp.isfinite(y)
    n = mask.sum()
    mu = jnp.sum(jnp.where(mask, y, 0.0)) / n
    var = jnp.sum(jnp.where(mask, jnp.square(y - mu), 0.0)) / jnp.maximum(n - 1, 1)
    sd = jnp.where((n > 1) & (jnp.sqrt(var) >= 1e-8), jnp.sqrt(var), 1.0)
    return (y - mu) / sd, mu, sd


def covariance(h: Hyper, F, mask) -> Float[Array, "n n"]:
    """Noisy training covariance, padded rows and columns replaced by an identity block."""
    K = kernel(F, h.ls) + h.noise * jnp.eye(len(mask))
    return utils.mask_covariance(K, mask)


def neg_log_posterior(h: Hyper, F, y) -> Scalar:
    """-(exact marginal log likelihood + log priors) / n, as gpytorch's ExactMarginalLogLikelihood.
    nan entries of y mark padding and drop out.
    """
    mask = jnp.isfinite(y)
    n, D = mask.sum(), F.shape[-1]
    L = cholesky(covariance(h, F, mask), lower=True)
    r = jnp.where(mask, y - h.mean, 0.0)
    alpha = cho_solve((L, True), r)
    mll = -0.5 * r @ alpha - jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * n * jnp.log(2 * jnp.pi)
    log_prior = jnp.sum(lognormal_logpdf(h.ls, *ls_prior(D))) + lognormal_logpdf(h.noise, *NOISE_PRIOR)
    return -(mll + log_prior) / n


def fit(F, y) -> Hyper:
    """MAP fit from the prior modes, L-BFGS-B with BoTorch's lower bounds."""
    D = F.shape[-1]
    loc, scale = ls_prior(D)
    start = Hyper(
        jnp.full(D, jnp.exp(loc - scale**2)), jnp.asarray(0.0), jnp.exp(NOISE_PRIOR[0] - NOISE_PRIOR[1] ** 2)
    )
    lo = Hyper(jnp.full(D, LS_MIN), jnp.asarray(-jnp.inf), jnp.asarray(NOISE_MIN))
    hi = Hyper(jnp.full(D, jnp.inf), jnp.asarray(jnp.inf), jnp.asarray(jnp.inf))
    result = vlse.optim.minimise(neg_log_posterior, start, bounds=(lo, hi), args=(F, y), max_iterations=200)
    return result.x


class Posterior(NamedTuple):
    h: Hyper
    L: Float[Array, "n n"]
    alpha: Float[Array, "n"]

    mask: Float[Array, "n"]

    @staticmethod
    def condition(h: Hyper, F, y) -> "Posterior":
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


# ---------------------------------------------------------------------------------------------
# region Loop


def suggest(key, features, rep: Representation, Z, y_std, raw_samples: int, num_restarts: int):
    """Maximize LogEI (of -y, BoTorch maximizes) over the parameter box."""
    F = features(Z, Z)
    h = fit(F, -y_std)
    post = Posterior.condition(h, F, -y_std)
    best_f = jnp.nanmax(-y_std)

    def neg_log_ei(z):
        mean, var = post.predict(features(Z, z[None, :]))
        # BoTorch's LogEI maximizes: improvement of the posterior of -y over best_f
        return -acquisition.log_expected_improvement(-mean, jnp.sqrt(var), -best_f)

    key_raw, key_select = jr.split(key)
    raw = jr.uniform(key_raw, (raw_samples, len(rep.lo)), minval=rep.lo, maxval=rep.hi)
    scores = -jax.lax.map(neg_log_ei, raw, batch_size=64)
    starts = raw[acquisition.boltzmann_select(key_select, scores, num_restarts, eta=1.0)]
    solve = lambda z0: vlse.optim.minimise(neg_log_ei, z0, bounds=(rep.lo, rep.hi), max_iterations=200)
    results = jax.lax.map(solve, starts)
    best = jnp.nanargmin(results.f)
    return results.x[best]


@register("shared")
def run(
    key: Key,
    oracle: Oracle,
    problem: Problem,
    representation: str = "free",
    geometry: str = "rkhs",
    m: int | None = None,
    raw_samples: int = 512,
    num_restarts: int = 10,
) -> None:
    """One cell of the 2x2 design on the BoTorch-replica loop.
    m defaults to 16 atoms for the fixed basis (as botorch_fixed and cmaes) and 8 free atoms.
    """
    m = (16 if representation == "fixed" else 8) if m is None else m
    key_rep, key_ref, key_init, key = jr.split(key, 4)
    if representation == "fixed":
        rep = fixed_representation(jr.fold_in(key_rep, 0), problem, m)
    elif representation == "free":
        rep = free_representation(problem, m)
    else:
        raise ValueError(representation)
    if geometry == "ard":
        features = ard_features(rep)
    elif geometry in ("rkhs", "l2"):
        features = function_features(key_ref, rep, problem, geometry)
    else:
        raise ValueError(geometry)

    p = len(rep.lo)
    Z = jr.uniform(key_init, (problem.n_init, p), minval=rep.lo, maxval=rep.hi)
    y = jnp.asarray([oracle(rep.to_function(z)) for z in Z])

    # buffers grow in powers of two, padded with copies of the first point and nan values,
    # so each size compiles once
    step = eqx.filter_jit(
        lambda key, Z, y_std: suggest(key, features, rep, Z, y_std, raw_samples, num_restarts)
    )
    n = len(y)
    while True:
        size = 1 << max(n - 1, 1).bit_length()
        Zp = jnp.concatenate([Z, jnp.broadcast_to(Z[0], (size - n, p))])
        yp = jnp.concatenate([y, jnp.full(size - n, jnp.nan)])
        key, sub = jr.split(key)
        y_std, _, _ = standardize(yp)
        z = step(sub, Zp, y_std)
        Z = jnp.concatenate([Z, z[None]])
        y = jnp.append(y, oracle(rep.to_function(z)))
        n += 1
