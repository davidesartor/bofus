"""Bayesian optimization in a K-dimensional subspace of function space, after
Kundu & Wycoff, "Active Subspaces in Infinite Dimension", AISTATS 2026, Section 6.3.

Both methods search g(c) = sum_i c_i q_i over the box c in [-rad, rad]^K with Ax:
  rand: q_i are K random functions drawn from rho (the "Rand" method, after Vellanki et al. 2019),
  asm:  q_i are the K leading eigenfunctions of the Monte Carlo active subspace operator
        C_B = (1/B) sum_b grad f(m_b) (x) grad f(m_b), m_b ~ rho (the "ASM" method).
The functional gradients are not observable here, so asm estimates them by forward differences
along a fixed RBF basis, every probe charged to the oracle (see README.md).

H is L2([-1, 1]^d)^k with the inner product of bofus.rkhs.inner (L2 on the box, up to a
constant factor that cancels in every projection below).
"""

import logging
import warnings

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, Float, Key

from bofus import rkhs
from evaluation import Oracle, Problem, fixed_basis
from evaluation.design import A_RANGE, l_range


# ---------------------------------------------------------------------------------------------
# function-space helpers
# ---------------------------------------------------------------------------------------------


def sample_rho(key: Key, problem: Problem, n: int, m: int) -> rkhs.RBFMixture:
    """n iid draws from rho, the harness' function-space prior, shape (n, k, m, d)."""
    shape = (n, problem.k, m, problem.d)
    return rkhs.RBFMixture.sample(key, shape, l_range(problem), A_RANGE, problem.x_range)


def take(f: rkhs.RBFMixture, idx) -> rkhs.RBFMixture:
    return jax.tree.map(lambda z: z[idx], f)


def gram(
    f1: rkhs.RBFMixture, f2: rkhs.RBFMixture, problem: Problem, batch_size: int = 32
) -> Float[Array, "n1 n2"]:
    """L2(box)^k inner products <f1_i, f2_j> for f1 (n1, k, m1, d) and f2 (n2, k, m2, d)."""

    def one(a: rkhs.RBFMixture, b: rkhs.RBFMixture):
        # a (k, m1, d), b (k, m2, d): sum of the k component inner products
        return jnp.sum(rkhs.inner(a, b, None, problem.x_range, problem.periodic))

    row = jax.vmap(one, in_axes=(None, 0))  # one f1_i against every f2_j
    return jax.lax.map(lambda a: row(a, f2), f1, batch_size=batch_size)


def coordinates(Q: rkhs.RBFMixture, M: rkhs.RBFMixture, problem: Problem) -> np.ndarray:
    """Coefficients of the L2 projections of M onto span(Q): (Q*Q)^-1 Q*M, shape (n_M, K)."""
    QQ = np.asarray(gram(Q, Q, problem))
    QM = np.asarray(gram(Q, M, problem))
    return np.linalg.lstsq(QQ, QM, rcond=None)[0].T


def combine(Q: rkhs.RBFMixture, c: Float[Array, "K"]) -> rkhs.RBFMixture:
    """sum_i c_i q_i for Q of shape (K, k, m, d), as one mixture (k, K m, d)."""
    K, k, m, d = Q.l.shape
    stack = lambda z: jnp.moveaxis(z, 0, 1).reshape(k, K * m, *z.shape[3:])  # noqa: E731
    return rkhs.RBFMixture(stack(Q.l), stack(Q.x), stack(c[:, None, None] * Q.a))


# ---------------------------------------------------------------------------------------------
# black-box active subspace estimate (asm)
# ---------------------------------------------------------------------------------------------


def fd_gradients(
    oracle: Oracle,
    problem: Problem,
    base: rkhs.RBFMixture,
    m_grad: int,
    step: float,
    key: Key,
) -> tuple[rkhs.RBFMixture, np.ndarray]:
    """Riesz gradients of f at each base function, projected on a fixed basis Phi.

    For each base u_b the oracle is called at u_b and at u_b + step phi_j for each of the
    k m_grad basis atoms phi_j (forward differences, 1 + k m_grad evaluations per gradient).
    The directional derivatives D_bj ~ <phi_j, grad f(u_b)> give the L2 projection of the
    gradient onto span(Phi): g_b = sum_j C_bj phi_j with (Phi* Phi) C_b = D_b.
    Returns the basis (k, m_grad, d) as a mixture with zero amplitudes and C of shape (B, k, m_grad).
    """
    k = problem.k
    basis = fixed_basis(key, problem, m_grad)
    phi = basis.mixture(jnp.zeros((k, m_grad)))
    B, _, m = base.a.shape

    # base atoms and basis atoms in one mixture, so all probes share a shape (one compile)
    cat = lambda z, w: jnp.concatenate([z, w], axis=1)  # noqa: E731
    D = np.zeros((B, k, m_grad))
    for b in range(B):
        u = take(base, b)
        probe = rkhs.RBFMixture(cat(u.l, phi.l), cat(u.x, phi.x), cat(u.a, phi.a))
        y0 = oracle(probe)
        for i in range(k):
            for j in range(m_grad):
                yj = oracle(probe._replace(a=probe.a.at[i, m + j].add(step)))
                D[b, i, j] = (yj - y0) / step
    D[~np.isfinite(D)] = 0.0  # a failed probe carries no derivative information

    # Gram of the basis atoms, block diagonal over the k outputs: solve per output
    C = np.zeros_like(D)
    for i in range(k):
        # m_grad single-atom functions, shape (m_grad, 1 output, 1 atom, d)
        atoms = rkhs.RBFMixture(
            phi.l[i, :, None, None, :], phi.x[i, :, None, None, :], jnp.ones((m_grad, 1, 1))
        )
        Ki = np.asarray(gram(atoms, atoms, problem))
        C[:, i, :] = np.linalg.lstsq(Ki, D[:, i, :].T, rcond=1e-10)[0].T
    return phi, C


def active_subspace(
    phi: rkhs.RBFMixture, C: np.ndarray, problem: Problem, rel_tol: float = 1e-10
) -> tuple[rkhs.RBFMixture, np.ndarray]:
    """Eigenfunctions of C_B = (1/B) sum_b g_b (x) g_b by the Gram trick (Lemma 1):
    Gamma = G*G, Gamma v_i = sigma_i v_i, w_i = G v_i / sqrt(sigma_i), in decreasing order.
    Returns the eigenfunctions (n_pos, k, m_grad, d) with positive eigenvalue and the
    eigenvalues of Gamma / B (those of C_B), all of them.
    """
    B, k, m = C.shape
    grads = rkhs.RBFMixture(
        jnp.broadcast_to(phi.l, (B, k, m, problem.d)),
        jnp.broadcast_to(phi.x, (B, k, m, problem.d)),
        jnp.asarray(C),
    )
    Gamma = np.asarray(gram(grads, grads, problem))
    Gamma = 0.5 * (Gamma + Gamma.T)
    sigma, V = np.linalg.eigh(Gamma)
    sigma, V = sigma[::-1], V[:, ::-1]  # decreasing
    pos = sigma > rel_tol * max(sigma[0], 0.0) if sigma[0] > 0 else np.zeros_like(sigma, bool)
    W = (V[:, pos] / np.sqrt(sigma[pos])).T @ C.reshape(B, -1)  # (n_pos, k m)
    eig = rkhs.RBFMixture(
        jnp.broadcast_to(phi.l, (W.shape[0], k, m, problem.d)),
        jnp.broadcast_to(phi.x, (W.shape[0], k, m, problem.d)),
        jnp.asarray(W.reshape(-1, k, m)),
    )
    return eig, np.maximum(sigma, 0.0) / B


# ---------------------------------------------------------------------------------------------
# BO on the cube with Ax, as in the authors' bo.py
# ---------------------------------------------------------------------------------------------


def ax_loop(
    oracle: Oracle,
    Q: rkhs.RBFMixture,
    X_init: np.ndarray,
    rad: float,
    seed: int,
) -> None:
    """Evaluate the projected initial design, attach it to an Ax Client with default settings,
    then ask Ax for one trial at a time until the oracle's budget is exhausted.
    """
    import torch
    from ax import Client, RangeParameterConfig

    # Ax gives every module its own INFO logger, quiet them all
    for name in list(logging.root.manager.loggerDict):
        if name == "ax" or name.startswith("ax."):
            logging.getLogger(name).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", module=r"(ax|botorch|gpytorch|linear_operator)\b.*")
    # one thread: torch's intra-op pool next to JAX's slowed each Ax step 100x on 4 cores
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    K = X_init.shape[1]
    names = [f"x{p}" for p in range(K)]
    finite: list[float] = []

    def objective(params: dict) -> float:
        c = jnp.asarray([params[n] for n in names])
        y = oracle(combine(Q, c))  # raises BudgetExhausted when done
        if np.isfinite(y):
            finite.append(y)
            return y
        # the authors feed failed evaluations the worst value seen (NA_VAL = max fM)
        return max(finite) if finite else 0.0

    # initial design first: it is charged to the oracle whatever Ax does next
    y_init = [objective(dict(zip(names, map(float, x)))) for x in X_init]

    client = Client()
    client.configure_experiment(
        name="kundu",
        parameters=[
            RangeParameterConfig(name=n, bounds=(-rad, rad), parameter_type="float")
            for n in names
        ],
    )
    client.configure_optimization(objective="-1 * obj")  # Ax maximizes, we minimize
    client.configure_generation_strategy(initialization_random_seed=seed)
    for x, y in zip(X_init, y_init):
        trial = client.attach_trial(parameters=dict(zip(names, map(float, x))))
        client.complete_trial(trial_index=trial, raw_data={"obj": float(y)})

    while True:
        for trial, params in client.get_next_trials(max_trials=1).items():
            client.complete_trial(trial_index=trial, raw_data={"obj": float(objective(params))})


def radius(coords: np.ndarray, scale: float) -> float:
    """Half-width of the search box: scale times the largest |coefficient| over the pool."""
    return float(scale * np.max(np.abs(coords)))


def numpy_seed(key: Key) -> int:
    return int(jr.randint(key, (), 0, 2**31 - 1))
