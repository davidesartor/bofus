"""Phase-only diffractive beam splitters (spot-array generators) on the torus.

A thin phase grating of period 1 per axis has transmittance t(x) = exp(i phi(x)); the power
diffracted into order n is eta_n = |c_n|^2 with c_n the Fourier coefficients of t. The
candidate is the phase itself, phi = u (radians), so the target is periodic in x and also in
the value of u (u and u + 2 pi give the same grating). See README_fields.md.
"""

from typing import Callable
from jaxtyping import Float, Array, Scalar

import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np


# Gori et al. (1999): t = (1 + i a cos 2 pi x) / |.|, i.e. phi = arctan(a cos 2 pi x), with a
# fixed by eta_{-1} = eta_0 = eta_1, gives the optimal triplicator (verified in the tests)
GORI_A = 2.6571792875279
GORI_EFFICIENCY = 0.9255624740925

# best 3x3 spot-array efficiency we found: SLSQP on 4x4-harmonic phases (30 starts), then
# pixel-level L-BFGS on an annealed soft-min; two basins both reach 0.88560 (README_fields.md)
SPOTS_3X3_EFFICIENCY = 0.8856


class PhaseGrating:
    """-log(M^d min_n eta_n + eps) over the M^d central orders of a pixelated phase grating.

    The phase phi = u is sampled at the centres of n_grid^d pixels on [-1, 1)^d (period 2 per
    axis) and held constant on each pixel, so the efficiencies are those of a physically
    realizable piecewise-constant grating: the DFT times sinc(n / n_grid) per axis. This keeps
    every value above the infimum over all phase functions. The max-min objective equals
    -log(total efficiency) at equal spot intensities and penalizes any non-uniformity exactly.
    """

    def __init__(self, d: int = 1, M: int = 3, n_grid: int | None = None, eps: float = 1e-6):
        assert d in (1, 2) and M % 2 == 1
        self.d, self.k, self.M, self.eps = d, 1, M, eps
        self.periodic = (True,) * d
        self.n_grid = n = n_grid or (256 if d == 1 else 64)
        axis = -1 + (2 * jnp.arange(n) + 1) / n  # pixel centres on [-1, 1)
        grid = jnp.meshgrid(*[axis] * d, indexing="ij")
        self.x = jnp.stack(grid, axis=-1).reshape(-1, d)

        # target orders -(M-1)/2 .. (M-1)/2 per axis, as FFT indices, and pixel sinc factors
        orders = np.arange(M) - (M - 1) // 2
        self.index = orders % n
        self.sinc2 = jnp.asarray(np.sinc(orders / n) ** 2)

        if d == 1 and M == 3:
            self.optimum = float(-np.log(GORI_EFFICIENCY + eps))
        else:
            self.optimum = None
            if (d, M) == (2, 3):
                self.reference = float(-np.log(SPOTS_3X3_EFFICIENCY + eps))

    def efficiencies(self, phi: Float[Array, "..."]) -> Float[Array, "..."]:
        """Efficiencies of the M^d target orders for pixel phases of shape (n_grid,) * d."""
        c = jnp.fft.fftn(jnp.exp(1j * phi)) / phi.size
        eta = jnp.square(jnp.abs(c))
        for axis in range(self.d):
            eta = jnp.take(eta, self.index, axis=axis)
            shape = [1] * self.d
            shape[axis] = self.M
            eta = eta * self.sinc2.reshape(shape)
        return eta

    def phase(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Float[Array, "..."]:
        """Pixel phases phi = u at the pixel centres, shape (n_grid,) * d."""
        u = jax.vmap(lambda x: f(x, **f_kwargs))(self.x)[:, 0]
        return u.reshape((self.n_grid,) * self.d)

    def loss(self, phi: Float[Array, "..."]) -> Scalar:
        """-log(M^d min eta + eps) for pixel phases, finite for any finite phi."""
        eta = self.efficiencies(phi)
        return -jnp.log(eta.size * jnp.min(eta) + self.eps)

    @eqx.filter_jit
    def __call__(self, f: Callable[..., Float[Array, "k"]], **f_kwargs) -> Scalar:
        phi = self.phase(f, **f_kwargs)
        # nan_to_num keeps the target finite for non-finite candidates as well
        return self.loss(jnp.nan_to_num(phi, nan=0.0, posinf=0.0, neginf=0.0))


def gori_phase(x: Float[Array, "1"], a: float = GORI_A) -> Float[Array, "1"]:
    """Optimal triplicator phase at x in [-1, 1] (period 2)."""
    return jnp.arctan(a * jnp.cos(jnp.pi * x))
