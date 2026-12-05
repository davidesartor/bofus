"""S3-BFO: Sequential-Subspace-Search Bayesian Functional Optimisation.

Shilton, Gupta, Rana, Venkatesh, "Sequential Subspace Search for Functional Bayesian
Optimization Incorporating Experimenter Intuition", arXiv:2009.03543 (AISTATS 2023).
Reimplemented from the paper (Algorithm 2 and the supplementary), see README.md.

Every function lives on a fixed point set C of N points in the box (the paper's grid) and is
stored as its coefficients alpha on the kernel atoms kappa(., c_i), so g(x) = kappa(x, C) alpha
and its grid values are K_CC alpha. The basis draws h ~ GP(0, kappa) are drawn exactly on C
(truncated Karhunen-Loeve of K_CC) and extended off C by kriging, so every candidate, including
every affine combination b_s + sum_j lambda_j h_j, is one RBFMixture with N atoms per output.
"""

import math
from functools import partial

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax.scipy.linalg import cho_solve, cholesky
from jaxtyping import Array, Float, Key, Scalar
from vlse import optim

from bofus import rkhs, utils
from benchmark import Oracle, Problem, register


def rbf(l: Float[Array, "... d"], x1: Float[Array, "... d"], x2: Float[Array, "... d"]) -> Float[Array, "..."]:
    """Squared exponential kernel exp(-0.5 sum_j (x1_j - x2_j)^2 / l_j) on points."""
    return jnp.exp(-0.5 * jnp.sum(jnp.square(x1 - x2) / l, axis=-1))


@jax.jit
def factorize(K: Float[Array, "n n"], y: Float[Array, "n"]):
    """Cholesky factor and solves of K, with the trend b, the REML scale nu and its dof.
    A nan observation marks padding, masked to an identity block of the factor.
    """
    EPS, TINY = utils.eps(y.dtype), utils.tiny(y.dtype)
    mask = jnp.isfinite(y)
    dof = jnp.maximum(mask.sum() - 1, 1).astype(y.dtype)
    K = utils.mask_covariance(K, mask)
    y = jnp.where(mask, y, 0.0)

    # one solve for K^-1 @ 1 and K^-1 @ y, the trend b weights the observations by Ki_1
    K_chol = cholesky(K, lower=True)
    Ki_1, Ki_y = cho_solve((K_chol, True), jnp.stack([1.0 * mask, y], axis=-1)).T
    b = jnp.average(y, weights=Ki_1)

    # REML scale nu, one dof spent on b, floored at the float resolution of constant observations
    Ki_r = Ki_y - b * Ki_1
    nu = jnp.sum(jnp.where(mask, (y - b) * Ki_r, 0.0)) / dof
    resolution = EPS * jnp.max(jnp.abs(y))
    nu = jnp.maximum(nu, jnp.maximum(resolution**2, TINY))
    return K_chol, Ki_1, Ki_r, b, nu, dof


def reml_loglikelihood(K: Float[Array, "n n"], y: Float[Array, "n"]) -> Scalar:
    """REML likelihood: trend integrated out under a flat prior, scale nu concentrated."""
    K_chol, Ki_1, _, _, nu, dof = factorize(K, y)
    logdetK = 2.0 * jnp.sum(jnp.log(jnp.diag(K_chol))) + jnp.log(Ki_1.sum())
    return -0.5 * (dof * jnp.log(nu) + logdetK)


def point_set(key: Key, problem: Problem, n_points: int, lengthscale: float) -> Float[Array, "n d"]:
    """The paper's even grid of cell centres, rho points per axis with rho^d <= n_points (rho <= 100,
    the paper's N = 100 in 1-d). When such a grid is coarser than the kappa lengthscale (high d),
    fall back to a Latin hypercube of n_points points."""
    d, (lo, hi) = problem.d, problem.x_range
    rho = min(100, int(math.floor(n_points ** (1 / d) + 1e-9)))
    if (hi - lo) / rho <= lengthscale:
        axis = lo + (hi - lo) * (np.arange(rho) + 0.5) / rho
        grid = np.meshgrid(*[axis] * d, indexing="ij")
        return jnp.asarray(np.stack(grid, axis=-1).reshape(-1, d))
    return utils.rescale(utils.latin_hypercube_sample(key, (n_points, d)), lo, hi)


def karhunen_loeve(C: Float[Array, "n d"], l: float, tol: float) -> Float[Array, "n r"]:
    """W with K_CC ~ V diag(s) V^T, W = V diag(s^-1/2) on the eigenpairs with s > tol * max(s).
    A draw h ~ GP(0, kappa) on C is h_C = K_CC W z, z ~ N(0, I_r), with coefficients alpha = W z."""
    K = rbf(l, C[:, None], C[None])
    s, V = np.linalg.eigh(np.asarray(K))
    keep = s > tol * s.max()
    return jnp.asarray(V[:, keep] / np.sqrt(s[keep]))


def beta_ucb(t: int, d: int, delta: float) -> float:
    """GP-UCB beta_t of Brochu, Cora, de Freitas (2010), page 16, with nu = 1:
    2 log(t^(d/2 + 2) pi^2 / (3 delta)), t counting inner-loop iterations from 1."""
    return 2.0 * math.log(t ** (d / 2 + 2) * math.pi**2 / (3 * delta))


@partial(jax.jit, static_argnames="restarts")
def fit_gp(key: Key, d2: Float[Array, "B B"], y: Float[Array, "B"], restarts: int = 2):
    """Max-likelihood fit of the L2-SE kernel exp(-rho ||g - g'||^2 / 2) + nugget on observations
    padded with nan. Scale and constant trend are concentrated out (REML, factorize)."""
    mask = jnp.isfinite(y)
    valid = mask[:, None] & mask[None, :] & ~jnp.eye(len(y), dtype=bool)
    rho_scale = 1 / jnp.maximum(jnp.mean(d2, where=valid), utils.tiny(d2.dtype))
    lo = jnp.log(jnp.array([1e-3, 1e-6]))  # rho / rho_scale, nugget
    hi = jnp.log(jnp.array([1e3, 1e0]))

    def covariance(log_params):
        rho, g = jnp.exp(log_params) * jnp.array([rho_scale, 1.0])
        return jnp.exp(-0.5 * rho * jnp.maximum(d2, 0.0)) + g * jnp.eye(len(y))

    loss = lambda p: -reml_loglikelihood(covariance(p), y)
    starts = jr.uniform(key, (restarts, 2), minval=lo, maxval=hi)
    solve = lambda p0: optim.minimise(loss, p0, bounds=(lo, hi), max_iterations=50)
    res = jax.vmap(solve)(starts)
    best = jnp.nanargmin(jnp.where(jnp.isfinite(res.f), res.f, jnp.inf))
    log_params = res.x[best]
    K_chol, Ki_1, Ki_r, b, nu, _ = factorize(covariance(log_params), y)
    rho = jnp.exp(log_params[0]) * rho_scale
    return rho, K_chol, Ki_1, Ki_r, b, nu


def predict(model, d2: Float[Array, "B"], mask) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """Posterior mean and standard deviation of f (no nugget) at a function with squared L2
    distances d2 to the observations, the constant trend's uncertainty included."""
    rho, K_chol, Ki_1, Ki_r, b, nu = model
    k = jnp.where(mask, jnp.exp(-0.5 * rho * jnp.maximum(d2, 0.0)), 0.0)
    Ki_k = cho_solve((K_chol, True), k)
    trend = 1.0 - Ki_1 @ k
    var = 1.0 - k @ Ki_k + trend**2 / jnp.sum(Ki_1)
    return b + k @ Ki_r, jnp.sqrt(nu * jnp.maximum(var, 0.0))


@partial(jax.jit, static_argnames=("n_random", "n_local"))
def minimise_lcb(key, model, mask, c, p, Q, sqrt_beta, lam_max, n_random=1024, n_local=8):
    """argmin over lambda in [-lam_max, lam_max]^q of mu - sqrt(beta) sigma (GP-UCB on -f).
    Squared distances to the observations are quadratic in lambda: c + 2 p lambda + lambda Q lambda."""
    q = Q.shape[0]

    def lcb(lam):
        d2 = c + 2 * p @ lam + lam @ Q @ lam
        mu, sigma = predict(model, d2, mask)
        return mu - sqrt_beta * sigma

    lams = jr.uniform(key, (n_random, q), minval=-lam_max, maxval=lam_max)
    vals = jax.vmap(lcb)(lams)
    starts = lams[jnp.argsort(vals)[:n_local]]
    bounds = (-lam_max * jnp.ones(q), lam_max * jnp.ones(q))
    res = jax.vmap(lambda l0: optim.minimise(lcb, l0, bounds=bounds))(starts)
    f = jnp.where(jnp.isfinite(res.f), res.f, jnp.inf)
    return res.x[jnp.argmin(f)]


@register("shilton")
def run(
    key: Key,
    oracle: Oracle,
    problem: Problem,
    subspace_dim: int = 1,
    inner_budget: int = 30,
    kappa_lengthscale: float = 0.3,
    lam_max: float = 1.0,
    n_points: int = 1024,
    delta: float = 0.1,
    kl_tol: float = 1e-10,
) -> None:
    """S3-BFO. Defaults follow the paper's experiments (supplementary, "Details of Experimental
    Procedure"): subspace dimension 1, 30 inner-loop evaluations per subspace, SE prior kappa with
    lengthscale 0.3 (relative to a unit-width box), L2-SE model kernel K fitted by max likelihood,
    GP-UCB with Brochu's beta_t. lam_max, n_points, delta and kl_tol are ours, see README.md."""
    k, d, B = problem.k, problem.d, problem.budget
    lo, hi = problem.x_range
    ell = kappa_lengthscale * (hi - lo)  # paper's lengthscale is on A = [0, 1]
    key, key_c = jr.split(key)
    C = point_set(key_c, problem, n_points, ell)
    N = len(C)
    l = jnp.full((d,), ell**2)
    W = karhunen_loeve(C, l, kl_tol)  # (N, r)
    K_CC_W = rbf(l, C[:, None], C[None]) @ W  # (N, r)
    w = (hi - lo) ** d / N  # quadrature weight tau^m of the grid approximation of the L2 norm

    atoms_l = jnp.broadcast_to(l, (k, N, d))
    atoms_x = jnp.broadcast_to(C, (k, N, d))
    to_mixture = lambda alpha: rkhs.RBFMixture(atoms_l, atoms_x, alpha)

    def draw(key: Key, n: int) -> tuple[Float[Array, "n k N"], Float[Array, "n k N"]]:
        """n functions from GP(0, kappa) (independent per output): coefficients and grid values."""
        z = jr.normal(key, (n, k, W.shape[1]))
        return z @ W.T, z @ K_CC_W.T

    # all observations, padded to the budget: coefficients, grid values, values (nan = padding)
    A = np.zeros((B, k, N))
    G = np.zeros((B, k, N))
    y = np.full(B, np.nan)
    D2 = np.zeros((B, B))  # squared L2 distances between observed functions

    def observe(alpha, g) -> None:
        i = oracle.n
        value = oracle(to_mixture(jnp.asarray(alpha)))  # raises BudgetExhausted when done
        A[i], G[i], y[i] = alpha, g, value
        D2[i, : i + 1] = D2[: i + 1, i] = w * np.sum((G[: i + 1] - g) ** 2, axis=(1, 2))

    # D_[0]: n_init draws from GP(0, kappa) before the outer loop (supplementary, caching section)
    key, sub = jr.split(key)
    alphas, gs = map(np.asarray, draw(sub, problem.n_init))
    for alpha, g in zip(alphas, gs):
        observe(alpha, g)

    while True:  # outer loop, s = 0, 1, ... until the budget is spent
        best = int(np.nanargmin(y))
        b_alpha, b_g = A[best], G[best]  # origin b_s = best solution so far
        key, sub = jr.split(key)
        h_alpha, h_g = map(np.asarray, draw(sub, subspace_dim))  # (q, k, N)

        # squared distances from b_s + lambda h to the observations, as a quadratic in lambda
        Hf = h_g.reshape(subspace_dim, -1)
        Q = jnp.asarray(w * Hf @ Hf.T)
        for t in range(1, inner_budget + 1):  # inner loop: GP-UCB on U_s, model on D_[s] u D_s
            n = oracle.n
            diff = (b_g - G[:n]).reshape(n, -1)
            c = np.zeros(B)
            p = np.zeros((B, subspace_dim))
            c[:n] = w * np.sum(diff**2, axis=1)
            p[:n] = w * diff @ Hf.T
            mask = jnp.isfinite(jnp.asarray(y))
            key, k_fit, k_acq = jr.split(key, 3)
            model = fit_gp(k_fit, jnp.asarray(D2), jnp.asarray(y))
            sqrt_beta = math.sqrt(beta_ucb(t, subspace_dim, delta))
            lam = np.asarray(
                minimise_lcb(
                    k_acq, model, mask, jnp.asarray(c), jnp.asarray(p), Q, sqrt_beta, lam_max
                )
            )
            observe(b_alpha + np.tensordot(lam, h_alpha, 1), b_g + np.tensordot(lam, h_g, 1))
