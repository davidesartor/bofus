"""Bayesian Functional Optimization (BFO), Vien, Zimmermann & Toussaint, AAAI 2018.
https://doi.org/10.1609/aaai.v32i1.11830

Reimplemented from the paper, see README.md for the algorithm, defaults and deviations.

Candidates live in the RKHS H_k of the RBF kernel k(x, x') = exp(-|x - x'|^2 / (2 l1)), as
h = sum_i alpha_i k(z_i, .), one component function per output. A GP over H_k^K with the
functional RBF kernel K(h, g) = s2 exp(-|h - g|_H^2 / (2 l2)) models the objective. The
acquisition functional is maximized by functional gradient ascent h <- h + a_l (Du|h - lam h)
from random h{0} (multi-start); iterates stay in the span of the support centres of h{0} and of
all evaluated functions. The best iterate is sparsified to m centres by kernel matching pursuit
(with back-fitting) and evaluated.
"""

from functools import partial

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax.scipy.linalg import cho_solve, cholesky
from jaxtyping import Array, Float, Key
from vlse import optim

import alga
from alga import acquisition as acq
from alga import rkhs, utils
from benchmark import X_RANGE, Oracle

JITTER = 1e-10


def _k(z1: Float[Array, "... n d"], z2: Float[Array, "... p d"], l1) -> Float[Array, "... n p"]:
    """RKHS kernel k(z, z') = exp(-0.5 sum_j (z_j - z'_j)^2 / l1_j) on centre sets."""
    diff = z1[..., :, None, :] - z2[..., None, :, :]
    return jnp.exp(-0.5 * jnp.sum(diff**2 / l1, axis=-1))


# ---------------------------------------------------------------- GP over functions


def _fit_gp(key: Key, D2: Float[Array, "n n"], y: Float[Array, "n"], mask, restarts: int):
    """Maximum marginal likelihood of (l2, s2, g) for K = s2 exp(-D2 / (2 l2)) + g I, zero mean."""
    n = y.shape[0]
    mask2 = mask[:, None] & mask[None, :]
    off = mask2 & ~jnp.eye(n, dtype=bool) & (D2 > 0)
    med = jnp.nanmedian(jnp.where(off, D2, jnp.nan))
    med = jnp.where(jnp.isfinite(med) & (med > 0), med, 1.0)
    lo = jnp.array([jnp.log(med) + jnp.log(1e-2), jnp.log(5e-2), jnp.log(1e-6)])
    hi = jnp.array([jnp.log(med) + jnp.log(1e2), jnp.log(2e1), jnp.log(1.0)])
    yz = jnp.where(mask, y, 0.0)

    def nll(p):
        l2, s2, g = jnp.exp(p)
        K = s2 * jnp.exp(-0.5 * D2 / l2) + (g + JITTER) * jnp.eye(n)
        L = cholesky(utils.mask_covariance(K, mask), lower=True)
        a = cho_solve((L, True), yz)
        return 0.5 * yz @ a + jnp.sum(jnp.where(mask, jnp.log(jnp.diag(L)), 0.0))

    starts = jr.uniform(key, (restarts, 3), minval=lo, maxval=hi)
    starts = starts.at[0].set((lo + hi) / 2)
    res = jax.vmap(lambda s: optim.minimise(nll, s, bounds=(lo, hi)))(starts)
    best = jnp.nanargmin(jnp.where(jnp.isfinite(res.f), res.f, jnp.inf))
    l2, s2, g = jnp.exp(res.x[best])
    K = s2 * jnp.exp(-0.5 * D2 / l2) + (g + JITTER) * jnp.eye(n)
    L = cholesky(utils.mask_covariance(K, mask), lower=True)
    return l2, s2, L, cho_solve((L, True), yz)


# ---------------------------------------------------------------- one BO step


@partial(
    jax.jit,
    static_argnames=("m", "n_atoms", "restarts", "steps", "acquisition", "gp_restarts"),
)
def _propose(
    key: Key,
    X: Float[Array, "k n m d"],  # centres of the evaluated functions, padded
    A: Float[Array, "k n m"],  # their coefficients, zero on padding
    y: Float[Array, "n"],  # observed values (minimized), nan on padding
    l1: Float[Array, "d"],
    x_range: tuple[float, float],
    beta: Float[Array, ""],
    step_size: float,
    lam: float,
    *,
    m: int,
    n_atoms: int,
    restarts: int,
    steps: int,
    acquisition: str,
    gp_restarts: int,
):
    k, n, _, d = X.shape
    mask = jnp.isfinite(y)
    key_gp, key_x, key_a = jr.split(key, 3)

    # Gram of all observed support centres, and inner products / distances between observations
    Zo = X.reshape(k, n * m, d)
    Goo = _k(Zo, Zo, l1)  # (k, nm, nm)
    Go_blocks = Goo.reshape(k, n, m, n, m)
    F = jnp.einsum("csa,csatb,ctb->st", A, Go_blocks, A)  # <h_s, h_t>_H summed over outputs
    obs_n2 = jnp.diag(F)
    D2 = jnp.maximum(obs_n2[:, None] + obs_n2[None, :] - 2 * F, 0.0)

    # GP on standardized values, minimization
    mu_y = jnp.nanmean(y)
    sd_y = jnp.sqrt(jnp.nanmean((y - mu_y) ** 2))
    sd_y = jnp.where(sd_y > 0, sd_y, 1.0)
    ys = jnp.where(mask, (y - mu_y) / sd_y, jnp.nan)
    l2, s2, L, alpha = _fit_gp(key_gp, D2, ys, mask, gp_restarts)
    y_best = jnp.nanmin(ys)

    def acq_of_d2(d2):
        kt = jnp.where(mask, s2 * jnp.exp(-0.5 * d2 / l2), 0.0)
        mu = kt @ alpha
        v = jax.scipy.linalg.solve_triangular(L, kt, lower=True)
        sigma = jnp.sqrt(jnp.maximum(s2 - v @ v, 1e-12))
        if acquisition == "ei":
            return acq.log_expected_improvement(mu, sigma, y_best)
        if acquisition == "ucb":  # maximize the negated lower confidence bound
            return -(mu - jnp.sqrt(beta) * sigma)
        raise ValueError(f"unknown acquisition {acquisition!r}")

    # random starting functions h{0}, N centres each, per restart
    lo, hi = x_range
    Zi = jr.uniform(key_x, (restarts, k, n_atoms, d), minval=lo, maxval=hi)
    wi0 = jr.normal(key_a, (restarts, k, n_atoms)) * jnp.sqrt((m + 1) / n_atoms)

    def search(Zi, wi0):
        Goi = _k(Zo, Zi, l1)  # (k, nm, N)
        Gii = _k(Zi, Zi, l1)  # (k, N, N)

        def matvec(wo, wi):
            Gwo = jnp.einsum("cij,cj->ci", Goo, wo) + jnp.einsum("cij,cj->ci", Goi, wi)
            Gwi = jnp.einsum("cji,cj->ci", Goi, wo) + jnp.einsum("cij,cj->ci", Gii, wi)
            return Gwo, Gwi

        def evaluate(wo, wi):
            Gwo, Gwi = matvec(wo, wi)
            hn2 = jnp.sum(wo * Gwo) + jnp.sum(wi * Gwi)
            ip = jnp.einsum("ctj,ctj->t", A, Gwo.reshape(k, n, m))
            d2 = jnp.maximum(obs_n2 + hn2 - 2 * ip, 0.0)
            return d2

        def step(carry, l):
            wo, wi, best_u, best_wo, best_wi = carry
            d2 = evaluate(wo, wi)
            u, s = jax.value_and_grad(acq_of_d2)(d2)
            s = jnp.where(mask, s, 0.0)
            better = u > best_u
            best_u = jnp.where(better, u, best_u)
            best_wo = jnp.where(better, wo, best_wo)
            best_wi = jnp.where(better, wi, best_wi)
            # functional gradient of u - lam/2 |h|^2:  sum_t s_t (2 h - 2 h_t) - lam h
            c = 2 * jnp.sum(s) - lam
            go = c * wo - 2 * (s[None, :, None] * A).reshape(k, n * m)
            gi = c * wi
            Ggo, Ggi = matvec(go, gi)
            gnorm = jnp.sqrt(jnp.maximum(jnp.sum(go * Ggo) + jnp.sum(gi * Ggi), 0.0))
            a = step_size * jnp.sqrt(l2) / (jnp.maximum(gnorm, 1e-30) * jnp.sqrt(l + 1.0))
            a = jnp.where(jnp.isfinite(a) & (gnorm > 0), a, 0.0)
            return (wo + a * go, wi + a * gi, best_u, best_wo, best_wi), None

        wo0 = jnp.zeros((k, n * m))
        init = (wo0, wi0, -jnp.inf, wo0, wi0)
        (wo, wi, best_u, best_wo, best_wi), _ = jax.lax.scan(step, init, jnp.arange(steps))
        u_last = acq_of_d2(evaluate(wo, wi))
        last = u_last > best_u
        best_wo = jnp.where(last, wo, best_wo)
        best_wi = jnp.where(last, wi, best_wi)
        return jnp.maximum(u_last, best_u), best_wo, best_wi

    us, wos, wis = jax.vmap(search)(Zi, wi0)
    r = jnp.nanargmax(jnp.where(jnp.isfinite(us), us, -jnp.inf))
    w = jnp.concatenate([wos[r], wis[r]], axis=-1)  # (k, nm + N)
    Z = jnp.concatenate([Zo, Zi[r]], axis=1)  # (k, nm + N, d)
    valid = jnp.concatenate(
        [jnp.repeat(mask, m)[None].repeat(k, 0), jnp.ones((k, n_atoms), bool)], axis=1
    )
    centres, coefs = jax.vmap(lambda Z, w, v: _kmp(Z, w, v, l1, m))(Z, w, valid)
    return centres, coefs, us[r]


def _kmp(Z: Float[Array, "p d"], w: Float[Array, "p"], valid, l1, m: int):
    """Kernel matching pursuit with back-fitting (Vincent & Bengio 2002) in the RKHS norm:
    greedily pick m dictionary centres (the support of h) and refit their coefficients by
    projecting h onto their span after every pick.
    """
    hz = _k(Z, Z, l1) @ w  # h(z) = <h, k(z, .)>
    slots = jnp.arange(m)

    def pick(carry, j):
        sel, beta, r = carry
        taken = jnp.zeros(Z.shape[0], bool).at[sel].set(slots < j)
        score = jnp.where(valid & ~taken, r**2, -jnp.inf)
        sel = sel.at[j].set(jnp.argmax(score))
        used = slots <= j
        S = Z[sel]
        G = utils.mask_covariance(_k(S, S, l1) + JITTER * jnp.eye(m), used)
        beta = jnp.linalg.solve(G, jnp.where(used, hz[sel], 0.0))
        beta = jnp.where(used, beta, 0.0)
        r = hz - _k(Z, S, l1) @ beta
        return (sel, beta, r), None

    init = (jnp.zeros(m, int), jnp.zeros(m), hz)
    (sel, beta, _), _ = jax.lax.scan(pick, init, slots)
    return Z[sel], beta


# ---------------------------------------------------------------- driver


def _bucket(n: int) -> int:
    """Padded number of observations, a power of two to bound recompilation."""
    return max(16, 1 << (n - 1).bit_length())


def run(
    key: Key,
    oracle: Oracle,
    m: int = 8,
    acquisition: str = "ei",
    n_atoms: int = 32,
    restarts: int = 8,
    steps: int = 100,
    step_size: float = 0.5,
    lam: float = 0.01,
    ucb_nu: float = 1.0,
    ucb_delta: float = 0.1,
    gp_restarts: int = 4,
) -> None:
    """BFO: GP over H_k, acquisition maximized by functional gradient ascent, KMP to m centres."""
    k, d = oracle.k, oracle.d
    key_l, key_init, key = jr.split(key, 3)

    # RKHS bandwidth l1: the coverage lengthscale of our prior for m atoms (shared basis rule)
    l1 = jnp.asarray(alga.fixed_basis(key_l, d, k, m, X_RANGE, oracle.periodic).l[0, 0])

    Xs, As, ys = [], [], []

    def evaluate(x, a):
        u = rkhs.RBFMixture(jnp.broadcast_to(l1, x.shape), x, a, X_RANGE, oracle.periodic)
        y = oracle(u)  # raises BudgetExhausted when done
        Xs.append(np.asarray(x))
        As.append(np.asarray(a))
        ys.append(y)

    # initial design: our prior's centres and amplitudes, re-expressed in H_k (bandwidth l1)
    design = rkhs.RBFMixture.sample(key_init, (oracle.n_init, k, m, d), X_RANGE, periodic=oracle.periodic)
    for i in range(oracle.n_init):
        evaluate(design.x[i], design.a[i])

    while True:
        n = len(ys)
        n_pad = _bucket(n)
        X = np.zeros((n_pad, k, m, d))
        A = np.zeros((n_pad, k, m))
        y = np.full(n_pad, np.nan)
        X[:n], A[:n] = np.stack(Xs), np.stack(As)
        # non finite evaluations are masked out of the model, like padding
        y[:n] = np.where(np.isfinite(ys), ys, np.nan)

        # GP-UCB schedule (Srinivas et al. 2012) with n = d, as quoted in the paper
        t = n
        beta = ucb_nu * 2 * np.log(t ** (d / 2 + 2) * np.pi**2 / (3 * ucb_delta))

        key, sub = jr.split(key)
        propose = lambda: _propose(  # noqa: E731
            sub,
            jnp.asarray(X.transpose(1, 0, 2, 3)),
            jnp.asarray(A.transpose(1, 0, 2)),
            jnp.asarray(y),
            l1,
            X_RANGE,
            jnp.asarray(beta),
            step_size,
            lam,
            m=m,
            n_atoms=n_atoms,
            restarts=restarts,
            steps=steps,
            acquisition=acquisition,
            gp_restarts=gp_restarts,
        )[:2]
        # resumed runs replay the recorded proposals
        centres, coefs = oracle.cached("proposal", propose)
        evaluate(centres, coefs)
