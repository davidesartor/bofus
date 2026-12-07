"""Random search with GP sample paths: the kind of random functions Shilton et al. and Kundu &
Wycoff draw, as a reference sampler for the sampling study (EXPERIMENTS.md, E2 part B)."""

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, Float, Key

from benchmark import X_RANGE, Oracle


class FourierPath(eqx.Module):
    """u(x) = sqrt(2 / n) sum_j w_j cos(omega_j . z(x) + b_j) per output: a random Fourier
    feature draw from a zero-mean, unit-variance Matern-5/2 GP. Periodic inputs enter as
    (cos, sin) of their angle, so the path wraps."""

    omega: Float[Array, "k n e"]
    b: Float[Array, "k n"]
    w: Float[Array, "k n"]
    periodic: tuple[bool, ...] = eqx.field(static=True)

    def __call__(self, x: Float[Array, "d"]) -> Float[Array, "k"]:
        wraps = np.asarray(self.periodic)
        angle = jnp.pi * x[wraps]  # X_RANGE has period 2
        z = jnp.concatenate([x[~wraps], jnp.cos(angle), jnp.sin(angle)])
        features = jnp.cos(jnp.einsum("kne,e->kn", self.omega, z) + self.b)
        return jnp.sqrt(2.0 / self.w.shape[-1]) * jnp.sum(self.w * features, axis=-1)


def sample_path(key: Key, d: int, k: int, periodic, lengthscale: float, n: int = 512) -> FourierPath:
    """One path; Matern-5/2 spectral density: omega = g / sqrt(chi2_5 / 5) / lengthscale."""
    periodic = tuple(periodic) if periodic is not None else (False,) * d
    e = d + sum(periodic)
    key_g, key_c, key_b, key_w = jr.split(key, 4)
    nu = 2.5
    g = jr.normal(key_g, (k, n, e))
    chi2 = 2.0 * jr.gamma(key_c, nu, (k, n, 1))
    omega = g / jnp.sqrt(chi2 / (2 * nu)) / lengthscale
    b = jr.uniform(key_b, (k, n), minval=0.0, maxval=2 * jnp.pi)
    w = jr.normal(key_w, (k, n))
    return FourierPath(omega, b, w, periodic)


def run(key: Key, oracle: Oracle, l_range: tuple[float, float] = (0.05, 1.0)) -> None:
    """Random search over GP paths, the lengthscale of each draw log-uniform in l_range times
    the box width (no single lengthscale is right for every target)."""
    width = X_RANGE[1] - X_RANGE[0]
    while True:
        key, key_l, key_path = jr.split(key, 3)
        log_l = jr.uniform(key_l, minval=np.log(l_range[0]), maxval=np.log(l_range[1]))
        oracle(sample_path(key_path, oracle.d, oracle.k, oracle.periodic, width * float(jnp.exp(log_l))))
