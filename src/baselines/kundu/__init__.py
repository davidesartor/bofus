"""Kundu & Wycoff, "Active Subspaces in Infinite Dimension", AISTATS 2026: subspace BO baselines.

kundu_rand: BO with Ax over the span of R random functions from rho.
kundu_asm:  BO with Ax over the span of the R leading eigenfunctions of the active subspace
            operator, its functional gradients estimated by forward differences that are
            charged to the oracle budget (the paper uses free adjoint gradients).
See README.md for the protocol, the defaults and the deviations from the paper.
"""

import warnings

import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Key

from evaluation import Oracle, Problem, register

from .subspace import (
    active_subspace,
    ax_loop,
    coordinates,
    fd_gradients,
    numpy_seed,
    radius,
    sample_rho,
    take,
)


@register("kundu_rand")
def run_rand(
    key: Key,
    oracle: Oracle,
    problem: Problem,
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

    pool = sample_rho(key_pool, problem, n_pool, m)
    inds_start = rng.choice(n_pool, problem.n_init, replace=False)
    u_inds = rng.choice(n_pool, R, replace=False)  # independent of inds_start, as in bo.py
    Q = take(pool, u_inds)
    coords = coordinates(Q, pool, problem)
    ax_loop(oracle, Q, coords[inds_start], radius(coords, rad_scale), seed)


@register("kundu_asm")
def run_asm(
    key: Key,
    oracle: Oracle,
    problem: Problem,
    R: int | str = 4,
    m: int = 8,
    n_grad: int | None = None,
    m_grad: int = 8,
    step: float = 1e-3,
    n_pool: int = 10_000,
    rad_scale: float = 1.5,
) -> None:
    """ASM: q_1..q_R the leading eigenfunctions of C_B = (1/B) sum_b grad f(m_b) (x) grad f(m_b).

    R: subspace dimension, or "gap" for the largest gap in the log spectrum (Constantine 2015).
    m: atoms per draw from rho.
    n_grad: B, the number of gradients, default problem.n_init. Each costs 1 + k m_grad evaluations.
    m_grad: size of the fixed RBF basis (per output) the finite differences probe.
    step: forward-difference step on the amplitude of a basis atom.
    n_pool, rad_scale: as in kundu_rand.
    """
    key_pool, key_basis, key_np = jr.split(key, 3)
    seed = numpy_seed(key_np)
    rng = np.random.default_rng(seed)
    n_grad = problem.n_init if n_grad is None else n_grad
    if isinstance(R, int) and R > n_grad:
        raise ValueError(f"R={R} exceeds the rank of C_B, at most n_grad={n_grad}")

    cost = n_grad * (1 + problem.k * m_grad) + problem.n_init
    if cost >= problem.budget:
        warnings.warn(
            f"kundu_asm: the gradient phase and initial design need {cost} evaluations, "
            f"the budget is {problem.budget}: no BO step will run"
        )

    # gradients at the first n_grad pool functions (iid draws), the initial design among them
    pool = sample_rho(key_pool, problem, n_pool, m)
    base = take(pool, jnp.arange(n_grad))
    inds_start = rng.choice(max(n_grad, problem.n_init), problem.n_init, replace=False)
    phi, C = fd_gradients(oracle, problem, base, m_grad, step, key_basis)

    eig, lam = active_subspace(phi, C, problem)
    n_pos = eig.a.shape[0]
    if n_pos == 0:
        raise RuntimeError("kundu_asm: every estimated gradient vanishes, no subspace to search")
    if R == "gap":
        if n_pos < 2:
            R = 1
        else:
            log_lam = np.log(lam[:n_pos])
            R = int(np.argmax(log_lam[:-1] - log_lam[1:])) + 1
    R = min(int(R), n_pos)  # fewer positive eigenvalues than R: search all of them

    Q = take(eig, jnp.arange(R))
    coords = coordinates(Q, pool, problem)  # = <q_i, m> since the q_i are orthonormal
    ax_loop(oracle, Q, coords[inds_start], radius(coords, rad_scale), seed)
