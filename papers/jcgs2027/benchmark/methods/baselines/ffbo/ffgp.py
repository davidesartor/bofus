"""Scalar-output function-on-function GP and its functional gradient ascent, after Huang et al. 2026.

Functions live in a fixed finite span: the atoms of the initial design (k components, M atoms each)
plus the constant function. Every candidate is a coefficient array theta of shape (k, M + 1), the
last column the constant. The functional gradient of the UCB lies in the span of the current
iterate and the observed inputs, so gradient ascent never leaves the span (see README).

L2 inner products are the average over a fixed quadrature set on the box (the uniform probability
measure, as the official code's [0, 1] domain), P_j = B_j^T B_j / N for the basis values B_j, and
are stored through a square root R_j with P_j = R_j^T R_j so squared distances are Euclidean.
"""

import dataclasses

import numpy as np
import scipy.optimize
import torch
from jaxtyping import Float
from torch import Tensor

from alga import rkhs

DIST_JITTER = (
    2e-5  # added to every squared L2 distance, as dis.ffgp in the official code
)
VAR_FLOOR = 1e-8  # abs(var) + 1e-8, as ucb.ffgp in the official code


@dataclasses.dataclass(frozen=True)
class SpanFunction:
    """Candidate u(x) = sum_a theta_ja phi_ja(x) + c_j for each output component j."""

    mixture: rkhs.RBFMixture  # (k, M, d) atoms with the coefficients as amplitudes
    offset: Float[Tensor, "k"]

    def __call__(self, x: Float[Tensor, "... d"]) -> Float[Tensor, "... k"]:
        return self.mixture(x) + self.offset


def span_function(
    atoms: rkhs.RBFMixture, theta: Float[Tensor, "k M+1"]
) -> SpanFunction:
    return SpanFunction(atoms.replace(a=theta[:, :-1]), theta[:, -1])


def l2_root(
    atoms: rkhs.RBFMixture, xq: Float[Tensor, "N d"]
) -> Float[Tensor, "k M+1 M+1"]:
    """R with R_j^T R_j the L2 Gram matrix of atoms and constant on the quadrature, per component."""
    offsets = xq[:, None, None, :] - atoms.x
    B = torch.exp(rkhs.log_rbf(offsets, atoms.l, atoms.x_range, atoms.periodic))
    B = torch.cat(
        [B, torch.ones(*B.shape[:-1], 1, dtype=B.dtype)], dim=-1
    )  # (N, k, M+1)
    P = torch.einsum("nja,njb->jab", B, B) / xq.shape[0]
    w, U = torch.linalg.eigh(P)
    return torch.sqrt(torch.clamp(w, min=0.0))[..., :, None] * U.mT


def embed(
    R: Float[Tensor, "k M+1 M+1"], theta: Float[Tensor, "... k M+1"]
) -> Float[Tensor, "... k M+1"]:
    """Coordinates whose Euclidean distances are the L2 distances, per component."""
    return torch.einsum("jab,...jb->...ja", R, theta)


def sq_dist(
    z: Float[Tensor, "k M+1"], Z: Float[Tensor, "n k M+1"]
) -> Float[Tensor, "n k"]:
    return torch.sum((z - Z) ** 2, dim=-1)


def Dobs(
    R: Float[Tensor, "k M+1 M+1"], Thetas: Float[Tensor, "n k M+1"]
) -> Float[Tensor, "n n k"]:
    Z = embed(R, Thetas)
    return torch.sum((Z[:, None] - Z[None]) ** 2, dim=-1)


def matern52(h: Tensor) -> Tensor:
    """Matern 5/2 correlation in the geoR parametrization of the official code, h = r / psi."""
    return (1.0 + h + h**2 / 3.0) * torch.exp(-h)


def correlation(
    D: Float[Tensor, "... k"], log_psi: Float[Tensor, "k"]
) -> Float[Tensor, "..."]:
    """k_x on p = k input functions: r^2 = sum_j (||u_j - u'_j||^2 + jitter) / psi_j^2."""
    h = torch.sqrt(torch.sum((D + DIST_JITTER) * torch.exp(-2.0 * log_psi), dim=-1))
    return matern52(h)


def unpack(params: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """params = (log sigma2, log lambda, log psi_1..k)."""
    return torch.exp(params[0]), torch.exp(params[1]), params[2:]


def cov(params: Tensor, D: Float[Tensor, "n n k"]) -> Float[Tensor, "n n"]:
    sigma2, lam, log_psi = unpack(params)
    eye = torch.eye(D.shape[0], dtype=D.dtype)
    return sigma2 * correlation(D, log_psi) + (lam + 1e-9 * sigma2) * eye


def neg_log_lik(
    params: Tensor, D: Float[Tensor, "n n k"], y: Float[Tensor, "n"]
) -> Tensor:
    """log|Sigma| + y^T Sigma^-1 y with Sigma = sigma2 k_x + lambda I (like.ffgp, c = 1)."""
    L, info = torch.linalg.cholesky_ex(cov(params, D))
    if info != 0:
        return torch.tensor(1e25, dtype=D.dtype)
    v = torch.linalg.solve_triangular(L, y[:, None], upper=False)[:, 0]
    val = 2.0 * torch.sum(torch.log(torch.diagonal(L))) + v @ v
    return val if torch.isfinite(val) else torch.tensor(1e25, dtype=D.dtype)


def fit_hyperparameters(
    starts: np.ndarray,
    bounds: np.ndarray,
    D: Float[Tensor, "n n k"],
    y: Float[Tensor, "n"],
) -> tuple[np.ndarray, float]:
    """Minimize neg_log_lik over the log-parameter box from each start (L-BFGS-B, torch
    gradients), return the best."""

    def value_and_grad(p: np.ndarray) -> tuple[float, np.ndarray]:
        params = torch.tensor(p, requires_grad=True)
        val = neg_log_lik(params, D, y)
        if not val.requires_grad:  # the 1e25 fallback
            return float(val), np.zeros_like(p)
        (grad,) = torch.autograd.grad(val, params)
        return float(val), grad.numpy()

    results = [
        scipy.optimize.minimize(
            value_and_grad, s, jac=True, method="L-BFGS-B", bounds=bounds
        )
        for s in starts
    ]
    vals = np.array([r.fun if np.isfinite(r.fun) else np.inf for r in results])
    best = int(np.argmin(vals))
    return results[best].x, float(vals[best])


class UCB:
    """UCB of the FFGP posterior as a function of the squared distances to the observations."""

    def __init__(
        self,
        params: Tensor,
        D: Float[Tensor, "n n k"],
        y: Float[Tensor, "n"],
        u_t: float,
    ):
        self.params, self.u_t = params, u_t
        self.L = torch.linalg.cholesky(cov(params, D))
        self.alpha = torch.cholesky_solve(y[:, None], self.L)[:, 0]

    def __call__(self, D: Float[Tensor, "n k"]) -> Tensor:
        sigma2, _, log_psi = unpack(self.params)
        kv = sigma2 * correlation(D, log_psi)
        mu = kv @ self.alpha
        v = torch.linalg.solve_triangular(self.L, kv[:, None], upper=False)[:, 0]
        var = torch.abs(sigma2 - v @ v) + VAR_FLOOR
        return mu + torch.sqrt(self.u_t * var)


def functional_gradient_ascent(
    theta0: Float[Tensor, "k M+1"],
    Thetas: Float[Tensor, "n k M+1"],
    R: Float[Tensor, "k M+1 M+1"],
    params: Tensor,
    y: Float[Tensor, "n"],
    u_t: float,
    lr: float,
    lr_power: float,
    max_iter: int,
    tol: float,
) -> tuple[Tensor, float, int]:
    """FGA of the UCB in L2 (Algorithm 2 of the paper, loop of the official FFBO script).

    The Frechet derivative of UCB(u) = U(D_1(u), ..., D_n(u)), D_ij = ||u_j - u_ij||^2, is the
    function sum_i 2 dU/dD_ij (u_j - u_ij), whose coefficients are those of u_j - u_ij.
    Step u <- u + lr / l^lr_power * grad; stop when (UCB_l - UCB_{l-1})^2 < tol or after max_iter.
    """
    ucb = UCB(params, Dobs(R, Thetas), y, u_t)
    Zobs = embed(R, Thetas)
    theta = theta0
    with torch.no_grad():
        val = float(ucb(sq_dist(embed(R, theta), Zobs)))
    for l in range(max_iter):
        D = sq_dist(embed(R, theta), Zobs).requires_grad_(True)
        (G,) = torch.autograd.grad(ucb(D), D)
        with torch.no_grad():
            grad = 2.0 * torch.einsum("ij,ija->ja", G, theta - Thetas)
            theta = theta + lr / (l + 1.0) ** lr_power * grad
            new = float(ucb(sq_dist(embed(R, theta), Zobs)))
        converged, val = (new - val) ** 2 < tol, new
        if converged:
            return theta, val, l + 1
    return theta, val, max_iter
