"""Helpers shared by the mechanics targets (column, goddard, orbit)."""

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from jaxtyping import Array, Float


def on_grid(f: Callable[..., Float[Array, "k"]], s: Float[Array, "n"], **f_kwargs) -> Float[Array, "n k"]:
    """Values of a d=1 candidate at the points s in [-1, 1]."""
    return jax.vmap(lambda x: f(x[None], **f_kwargs))(s)


def interpolant(s: Float[Array, "n"], values: Float[Array, "n k"]) -> Callable[..., Float[Array, "k"]]:
    """Piecewise-linear candidate through (s_i, values_i), exact on the grid; ignores x_range etc."""
    s, values = jnp.asarray(s), jnp.asarray(values).reshape(len(s), -1)

    def f(x, **_):
        return jax.vmap(lambda v: jnp.interp(x[0], s, v), in_axes=1)(values)

    return f


def lbfgs(fun: Callable, z0: np.ndarray, maxiter: int = 2000) -> np.ndarray:
    """Minimize a scalar jax function of a flat vector with scipy L-BFGS-B and jax gradients."""
    vg = jax.jit(jax.value_and_grad(fun))

    def wrapped(z):
        v, g = vg(jnp.asarray(z))
        return float(v), np.asarray(g, dtype=float)

    opts = dict(maxiter=maxiter, maxfun=2 * maxiter, gtol=1e-12, ftol=1e-15)
    return so.minimize(wrapped, np.asarray(z0, float), jac=True, method="L-BFGS-B", options=opts).x
