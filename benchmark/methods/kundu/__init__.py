"""Kundu & Wycoff, "Active Subspaces in Infinite Dimension", AISTATS 2026: subspace BO baseline.

kundu_rand: BO with Ax over the span of R random functions from rho.
See README.md for the protocol, the defaults and the deviations from the paper.
"""

import jax.random as jr
import numpy as np
from jaxtyping import Key

from benchmark import Oracle

from .subspace import ax_loop, coordinates, numpy_seed, radius, sample_rho, take


def run_rand(
    key: Key,
    oracle: Oracle,
    R: int = 4,
    m: int = 8,
    n_pool: int = 10_000,
    rad_scale: float = 1.5,
) -> None:
    """Rand: q_1..q_R ~ rho, initial design = projections of n_init draws from rho.

    R: subspace dimension (the paper uses 2, 4 or 10 per problem, set from the ASM spectrum).
    m: atoms per draw from rho (the harness prior, as random_prior).
    n_pool: free draws from rho that the basis, the initial design and the box radius come from.
    rad_scale: box half-width over the largest |coefficient| of the pool (paper: 1.5).
    """
    key_pool, key_np = jr.split(key)
    seed = numpy_seed(key_np)
    rng = np.random.default_rng(seed)

    pool = sample_rho(key_pool, oracle, n_pool, m)
    inds_start = rng.choice(n_pool, oracle.n_init, replace=False)
    u_inds = rng.choice(n_pool, R, replace=False)  # independent of inds_start, as in bo.py
    Q = take(pool, u_inds)
    coords = coordinates(Q, pool)
    ax_loop(oracle, Q, coords[inds_start], radius(coords, rad_scale), seed)

