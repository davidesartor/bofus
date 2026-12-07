"""Analytic LogEI and its optimization over a box, as BoTorch's optimize_acqf defaults:
raw_samples draws (uniform in the box in BoTorch), num_restarts starts by Boltzmann selection (eta = 1, argmax kept),
L-BFGS-B from each start independently with gen_candidates_scipy's settings (at most 2000
iterations, scipy's factr = 1e7 and pgtol = 1e-5, 10 corrections, 20 line search steps), the best result.
"""

from typing import Callable, NamedTuple
from jaxtyping import Array, Float, Int, Key

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import jax.random as jr
import equinox as eqx
import vlse.optim

from . import gp, utils

# squared feature differences between two batches of parameter vectors, (n1, p), (n2, p) -> (n1, n2, D)
Features = Callable[[Float[Array, "n1 p"], Float[Array, "n2 p"]], Float[Array, "n1 n2 D"]]


@jax.jit
def log_expected_improvement(
    mu: Float[Array, "..."],
    sigma: Float[Array, "..."],
    y_best: Float[Array, "..."],
) -> Float[Array, "..."]:
    """Stable log EI: log(sigma) + log(pdf(z) + z * cdf(z)) (Ament et al. 2023).
    https://arxiv.org/abs/2310.20708
    """

    # sanitize inputs for the three branches to avoid NaNs and Infs in gradients
    z = (y_best - mu) / sigma
    EPS = utils.eps(z.dtype)
    z_asymptotic = -(EPS**-0.25)
    upper, lower = z > -1, z < z_asymptotic

    # branch1 (z > -1): direct evaluation
    z1 = jnp.where(upper, z, 0.0)
    log_h1 = jnp.log(jsp.stats.norm.pdf(z1) + z1 * jsp.stats.norm.cdf(z1))

    # branch2 (z_asymptotic <= z <= -1): stable log1mexp trick
    z2 = jnp.where(upper | lower, -2.0, z)
    log_h2 = (
        -(z2**2) / 2
        - jnp.log(2 * jnp.pi) / 2
        + jax.nn.log1mexp(
            -jnp.log(-z2)
            - jsp.stats.norm.logsf(-z2)
            - z2**2 / 2
            - jnp.log(2 * jnp.pi) / 2
        )
    )

    # branch3 (z < z_asymptotic): asymptotic expansion
    z3 = jnp.where(lower, z, 2.0 * z_asymptotic)
    log_h3 = -(z3**2) / 2 - jnp.log(2 * jnp.pi) / 2 - 2 * jnp.log(-z3)

    log_h = jnp.where(upper, log_h1, jnp.where(lower, log_h3, log_h2))
    return jnp.log(sigma) + log_h


@eqx.filter_jit
def boltzmann_select(
    key: Key,
    values: Float[Array, "n"],
    n: int,
    eta: float = 1.0,
) -> Int[Array, "n"]:
    """Sample n distinct indices with weights exp(eta * standardized values), keeping the argmax."""
    EPS = utils.eps(values.dtype)
    finite = jnp.isfinite(values)
    v = jnp.where(finite, values, jnp.nan)
    z = (v - jnp.nanmean(v)) / jnp.maximum(jnp.nanstd(v), EPS)
    logits = jnp.where(finite, eta * z, -jnp.inf).at[jnp.nanargmax(v)].set(jnp.inf)

    # gumbel top-k is sampling without replacement
    _, idx = jax.lax.top_k(logits + jr.gumbel(key, values.shape), n)
    return idx


class Step(NamedTuple):
    """What one suggestion found, for diagnostics."""

    log_ei: Float[Array, ""]  # LogEI at the suggestion
    moved: Int[Array, ""]  # restarts the optimizer moved from their start (flat LogEI: none)
    iterations: Int[Array, "r"]  # L-BFGS-B iterations per restart
    hyper: gp.Hyper  # the fitted GP: lengthscale per feature, constant mean, noise variance


def suggest(
    key: Key,
    features: Features,
    draw: Callable[[Key, int], Float[Array, "n p"]],
    lo: Float[Array, "p"],
    hi: Float[Array, "p"],
    Z: Float[Array, "n p"],
    y_std: Float[Array, "n"],
    raw_samples: int = 512,
    num_restarts: int = 10,
) -> tuple[Float[Array, "p"], Step]:
    """Fit the GP to standardized y (nan = padding) at parameters Z, then maximize LogEI of -y
    (BoTorch maximizes) over the box [lo, hi], from raw_samples candidates draw(key, raw_samples).
    Returns the suggestion and its Step diagnostics."""
    F = features(Z, Z)
    h = gp.fit(F, -y_std)
    post = gp.Posterior.condition(h, F, -y_std)
    best_f = jnp.nanmax(-y_std)

    def neg_log_ei(z):
        mean, var = post.predict(features(Z, z[None, :]))
        # improvement of the posterior of -y over best_f
        return -log_expected_improvement(-mean, jnp.sqrt(var), -best_f)

    key_raw, key_select = jr.split(key)
    raw = draw(key_raw, raw_samples)
    scores = -jax.lax.map(neg_log_ei, raw, batch_size=64)
    starts = raw[boltzmann_select(key_select, scores, num_restarts, eta=1.0)]
    solve = lambda z0: vlse.optim.minimise(
        neg_log_ei, z0, bounds=(lo, hi), max_iterations=2000, ftol=utils.SCIPY_FTOL
    )
    results = jax.lax.map(solve, starts)
    best = jnp.nanargmin(results.f)
    moved = jnp.sum(jnp.any(results.x != starts, axis=-1))
    return results.x[best], Step(-results.f[best], moved, results.iteration, h)
