"""Kundu & Wycoff, "Active Subspaces in Infinite Dimension", AISTATS 2026: subspace BO baseline.

kundu_rand: BO with Ax over the span of R random functions from rho.
See README.md for the protocol, the defaults and the deviations from the paper.
"""

import numpy as np
import torch

from benchmark import Oracle

from .subspace import ax_loop, coordinates, radius, sample_rho


def run_rand(
    seed: int,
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
    seed_pool, seed_np, seed_ax = np.random.SeedSequence([seed]).spawn(3)
    rng = np.random.default_rng(seed_np)
    generator = torch.Generator().manual_seed(int(seed_pool.generate_state(1)[0]))

    pool = sample_rho(generator, oracle, n_pool, m)
    inds_start = rng.choice(n_pool, oracle.n_init, replace=False)
    u_inds = rng.choice(n_pool, R, replace=False)  # independent of inds_start, as in bo.py
    Q = pool[torch.as_tensor(u_inds)]
    coords = coordinates(Q, pool)
    ax_loop(oracle, Q, coords[inds_start], radius(coords, rad_scale), int(seed_ax.generate_state(1)[0] % 2**31))

