from typing import NamedTuple

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, Key

from bofus import rkhs, utils

from .problem import Problem

# defaults shared by every method that uses RBF atoms
L_RANGE = (1e-3, None)  # squared lengthscales, upper bound defaults to d (see run.py)
A_RANGE = (-3.0, 3.0)  # amplitudes


def l_range(problem: Problem) -> tuple[float, float]:
    lo, hi = L_RANGE
    return lo, float(problem.d if hi is None else hi)


def initial_design(key: Key, problem: Problem, m: int) -> rkhs.RBFMixture:
    """n_init draws from the function-space prior, shape (n_init, k, m, d).
    Every method that can evaluate arbitrary functions starts from this design.
    """
    shape = (problem.n_init, problem.k, m, problem.d)
    return rkhs.RBFMixture.sample(key, shape, l_range(problem), A_RANGE, problem.x_range)


class FixedBasis(NamedTuple):
    """m RBF atoms with fixed locations and a shared squared lengthscale, per output."""

    l: Float[Array, "k m d"]
    x: Float[Array, "k m d"]

    def mixture(self, a: Float[Array, "k m"]) -> rkhs.RBFMixture:
        """The candidate function with coefficients a."""
        return rkhs.RBFMixture(self.l, self.x, a)


def fixed_basis(key: Key, problem: Problem, m: int) -> FixedBasis:
    """The fixed basis shared by the fixed-basis methods (BoTorch, CMA-ES, the 2x2 cells):
    m atoms per output at Latin hypercube locations, with the prior's median lengthscale
    for m atoms (the coverage lengthscale, no spread). Coefficients live in A_RANGE.
    """
    k, d = problem.k, problem.d
    prior = rkhs.RBFMixture.sample(
        key, (k, m, d), l_range(problem), A_RANGE, problem.x_range, sigma0=0.0
    )
    lo, hi = problem.x_range
    u = utils.latin_hypercube_sample(jr.fold_in(key, 1), (m, k * d)).reshape(m, k, d)
    x = utils.rescale(jnp.swapaxes(u, 0, 1), lo, hi)
    return FixedBasis(prior.l, x)
