"""Scalar-output function-on-function GP and its functional gradient ascent, after Huang et al. 2026.

Functions live in a fixed finite span: the atoms of the initial design (k components, M atoms each)
plus the constant function. Every candidate is a coefficient array theta of shape (k, M + 1), the
last column the constant. The functional gradient of the UCB lies in the span of the current
iterate and the observed inputs, so gradient ascent never leaves the span (see README).

L2 inner products are the average over a fixed quadrature set on the box (the uniform probability
measure, as the official code's [0, 1] domain), P_j = B_j^T B_j / N for the basis values B_j, and
are stored through a square root R_j with P_j = R_j^T R_j so squared distances are Euclidean.
"""

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax.scipy.optimize import minimize
import equinox as eqx
from jaxtyping import Array, Bool, Float

from bofus import rkhs

DIST_JITTER = (
    2e-5  # added to every squared L2 distance, as dis.ffgp in the official code
)
VAR_FLOOR = 1e-8  # abs(var) + 1e-8, as ucb.ffgp in the official code


class SpanFunction(eqx.Module):
    """Candidate u(x) = sum_a theta_ja phi_ja(x) + c_j for each output component j."""

    mixture: rkhs.RBFMixture  # (k, M, d) atoms with the coefficients as amplitudes
    offset: Float[Array, "k"]

    def __call__(self, x, x_range, periodic=None) -> Float[Array, "k"]:
        return self.mixture(x, x_range, periodic) + self.offset


def span_function(atoms: rkhs.RBFMixture, theta: Float[Array, "k M+1"]) -> SpanFunction:
    return SpanFunction(rkhs.RBFMixture(atoms.l, atoms.x, theta[:, :-1]), theta[:, -1])


def l2_root(
    atoms: rkhs.RBFMixture, xq: Float[Array, "N d"], x_range, periodic
) -> Array:
    """R (k, M+1, M+1) with R_j^T R_j the L2 Gram matrix of atoms and constant on the quadrature."""
    l = jnp.broadcast_to(atoms.l[None], (xq.shape[0], *atoms.l.shape))
    B = jnp.exp(
        rkhs.log_rbf(xq[:, None, None, :] - atoms.x[None], l, x_range, periodic)
    )
    B = jnp.concatenate(
        [B, jnp.ones(B.shape[:-1] + (1,), B.dtype)], axis=-1
    )  # (N, k, M+1)
    P = jnp.einsum("nja,njb->jab", B, B) / xq.shape[0]
    w, U = jnp.linalg.eigh(P)
    return jnp.sqrt(jnp.clip(w, 0.0))[..., :, None] * jnp.swapaxes(U, -1, -2)


def embed(R: Array, theta: Float[Array, "... k M+1"]) -> Float[Array, "... k M+1"]:
    """Coordinates whose Euclidean distances are the L2 distances, per component."""
    return jnp.einsum("jab,...jb->...ja", R, theta)


def sq_dist(
    z: Float[Array, "k M+1"], Z: Float[Array, "n k M+1"]
) -> Float[Array, "n k"]:
    return jnp.sum((z[None] - Z) ** 2, axis=-1)


def matern52(h):
    """Matern 5/2 correlation in the geoR parametrization of the official code, h = r / psi."""
    return (1.0 + h + h**2 / 3.0) * jnp.exp(-h)


def correlation(
    D: Float[Array, "... k"], log_psi: Float[Array, "k"]
) -> Float[Array, "..."]:
    """k_x on p = k input functions: r^2 = sum_j (||u_j - u'_j||^2 + jitter) / psi_j^2."""
    h = jnp.sqrt(jnp.sum((D + DIST_JITTER) * jnp.exp(-2.0 * log_psi), axis=-1))
    return matern52(h)


def unpack(params):
    """params = (log sigma2, log lambda, log psi_1..k)."""
    return jnp.exp(params[0]), jnp.exp(params[1]), params[2:]


def _cov(params, Dobs: Float[Array, "n n k"], mask: Bool[Array, "n"]):
    sigma2, lam, log_psi = unpack(params)
    n = mask.shape[0]
    I = jnp.eye(n, dtype=Dobs.dtype)
    S = sigma2 * correlation(Dobs, log_psi) + (lam + 1e-9 * sigma2) * I
    observed = mask[:, None] & mask[None, :]
    return jnp.where(observed, S, I)  # padded rows are an identity block


@jax.jit
def neg_log_lik(params, Dobs, y, mask) -> Float[Array, ""]:
    """log|Sigma| + y^T Sigma^-1 y with Sigma = sigma2 k_x + lambda I (like.ffgp, c = 1)."""
    L = jnp.linalg.cholesky(_cov(params, Dobs, mask))
    v = jsl.solve_triangular(L, jnp.where(mask, y, 0.0), lower=True)
    val = 2.0 * jnp.sum(jnp.log(jnp.diag(L))) + v @ v
    return jnp.where(jnp.isfinite(val), val, 1e25)


@jax.jit
def fit_hyperparameters(starts, lo, hi, Dobs, y, mask):
    """Minimize neg_log_lik over the log-parameter box [lo, hi] from each start, return the best.
    BFGS on the logit of the box position, so the box constraints hold without L-BFGS-B."""
    frac = jnp.clip((starts - lo) / (hi - lo), 1e-6, 1 - 1e-6)
    s0 = jnp.log(frac) - jnp.log1p(-frac)

    def to_params(s):
        return lo + (hi - lo) * jax.nn.sigmoid(s)

    def solve(s):
        res = minimize(
            lambda s: neg_log_lik(to_params(s), Dobs, y, mask), s, method="BFGS"
        )
        return to_params(res.x), neg_log_lik(to_params(res.x), Dobs, y, mask)

    params, vals = jax.vmap(solve)(s0)
    vals = jnp.where(jnp.isfinite(vals), vals, jnp.inf)
    i = jnp.argmin(vals)
    return params[i], vals[i]


def _ucb_of_dist(D, params, L, alpha, mask, u_t):
    sigma2, _, log_psi = unpack(params)
    kv = jnp.where(mask, sigma2 * correlation(D, log_psi), 0.0)
    mu = kv @ alpha
    v = jsl.solve_triangular(L, kv, lower=True)
    var = jnp.abs(sigma2 - v @ v) + VAR_FLOOR
    return mu + jnp.sqrt(u_t * var)


@eqx.filter_jit
def functional_gradient_ascent(
    theta0: Float[Array, "k M+1"],
    Thetas: Float[Array, "n k M+1"],
    R: Array,
    params,
    y: Float[Array, "n"],
    mask: Bool[Array, "n"],
    u_t,
    lr: float,
    lr_power: float,
    max_iter: int,
    tol: float,
):
    """FGA of the UCB in L2 (Algorithm 2 of the paper, loop of the official FFBO script).

    The Frechet derivative of UCB(u) = U(D_1(u), ..., D_n(u)), D_ij = ||u_j - u_ij||^2, is the
    function sum_i 2 dU/dD_ij (u_j - u_ij), whose coefficients are those of u_j - u_ij.
    Step u <- u + lr / l^lr_power * grad; stop when (UCB_l - UCB_{l-1})^2 < tol or after max_iter.
    """
    L = jnp.linalg.cholesky(_cov(params, _Dobs(R, Thetas), mask))
    alpha = jsl.cho_solve((L, True), jnp.where(mask, y, 0.0))
    Zobs = embed(R, Thetas)

    def ucb_D(D):
        return _ucb_of_dist(D, params, L, alpha, mask, u_t)

    def step(state):
        l, theta, val, _ = state
        D = sq_dist(embed(R, theta), Zobs)
        G = jax.grad(ucb_D)(D)  # (n, k), zero on padded rows
        grad = 2.0 * jnp.einsum("ij,ija->ja", G, theta[None] - Thetas)
        theta = theta + lr / (l + 1.0) ** lr_power * grad
        new = ucb_D(sq_dist(embed(R, theta), Zobs))
        return l + 1, theta, new, (new - val) ** 2 < tol

    def cond(state):
        l, _, _, converged = state
        return (l < max_iter) & ~converged

    val0 = ucb_D(sq_dist(embed(R, theta0), Zobs))
    l, theta, val, _ = jax.lax.while_loop(cond, step, (0, theta0, val0, False))
    return theta, val, l


def _Dobs(R, Thetas):
    Z = embed(R, Thetas)
    return jax.vmap(lambda z: sq_dist(z, Z))(Z)


Dobs = jax.jit(_Dobs)
