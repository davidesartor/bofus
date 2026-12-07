import math
from jaxtyping import Array, Bool, Float, Key

import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx


# scipy's L-BFGS-B stops once (f_k - f_k+1) / max(|f_k|, |f_k+1|, 1) <= factr * eps, factr = 1e7
SCIPY_FTOL = 1e7 * float(jnp.finfo(jnp.float64).eps)


def eps(dtype: jnp.dtype) -> float:
    """Machine epsilon of a floating dtype."""
    return float(jnp.finfo(dtype).eps)


def tiny(dtype: jnp.dtype) -> float:
    """Smallest positive normal number of a floating dtype."""
    return float(jnp.finfo(dtype).tiny)


@jax.jit
def rescale(
    x: Float[Array, "..."],
    low: Float[Array, "..."],
    high: Float[Array, "..."],
) -> Float[Array, "..."]:
    """Map unit-cube points to the box [low, high]."""
    return low + x * (high - low)


@jax.jit
def safe_sqrt(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """Square root with a zero subgradient wherever x <= 0."""
    positive = x > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, x, 1.0)), 0.0)


@jax.jit
def mask_covariance(
    cov: Float[Array, "... n n"],
    mask: Bool[Array, "... n"],
) -> Float[Array, "... n n"]:
    """Zero the masked-out rows/columns, an identity block keeps the factorization valid."""
    I = jnp.eye(cov.shape[-1], dtype=cov.dtype)
    observed = mask[..., None, :] & mask[..., :, None]
    return jnp.where(observed, cov, I)


@eqx.filter_jit
def latin_hypercube_sample(
    key: Key,
    shape: tuple[int, ...],
) -> Float[Array, "..."]:
    """Sample shape[0] unit-cube points, stratified over the flattened trailing dims."""
    n, *rest = shape
    dim = math.prod(rest)
    perm_key, u_key = jr.split(key)
    perm = jax.vmap(lambda k: jr.permutation(k, n))(jr.split(perm_key, dim))
    u = jr.uniform(u_key, (n, dim))
    x = (perm.T + u) / n
    return x.reshape(shape)
