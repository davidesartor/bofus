"""FFBO: Function-on-Function Bayesian Optimization (Huang, Xu, Jiang, Zhang, AAAI 2026),
specialized to scalar outputs. Reimplemented from the paper and the authors' R scripts.

Functions live in a fixed finite span: the atoms of the initial design (k components, M atoms each)
plus the constant function. Every candidate is a coefficient array theta of shape (k, M + 1), the
last column the constant. The functional gradient of the UCB lies in the span of the current
iterate and the observed inputs, so gradient ascent never leaves the span.

L2 inner products are the average over a fixed quadrature set on the box (the uniform probability
measure, as the official code's [0, 1] domain), P_j = B_j^T B_j / N for the basis values B_j, and
are stored through a square root R_j with P_j = R_j^T R_j so squared distances are Euclidean.
"""

import dataclasses
import math

import numpy as np
import scipy.optimize
import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from alga import rkhs, utils
from benchmark import X_RANGE, Oracle, Timer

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
    B = torch.exp(rkhs.log_rbf(offsets, atoms.l, atoms.domain))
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


def ml_fit(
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


# hyperparameter boxes of the official code, lower.th / upper.th (tau.y drops out)
SIGMA2_RANGE = (1e-3, 30.0)
PSI_RANGE = (1e-2, 10.0)
LAMBDA_RANGE = (1e-10, 1.0)


def _bounds(k: int) -> np.ndarray:
    return np.log([SIGMA2_RANGE, LAMBDA_RANGE] + [PSI_RANGE] * k)


def fit_hyperparameters(rng, warm, D, y, n_restarts: int) -> np.ndarray:
    """Maximum likelihood from a warm start (the previous estimate, as the official code's
    BOBYQA warm start) and n_restarts uniform starts in the log box (in place of DIRECT-L)."""
    bounds = _bounds(len(warm) - 2)
    starts = np.stack(
        [warm] + [rng.uniform(bounds[:, 0], bounds[:, 1]) for _ in range(n_restarts)]
    )
    params, _ = ml_fit(starts, bounds, D, y)
    return params if np.all(np.isfinite(params)) else np.asarray(warm)


def ucb_weight(t: int, n: int, delta: float) -> float:
    """beta_t / n^2 with beta_t = 2 log(t^2 pi^2 / 3) sqrt(log(2 / delta)), official ucb."""
    return (
        2.0
        * math.log(t**2 * math.pi**2 / 3.0)
        * math.sqrt(math.log(2.0 / delta))
        / n**2
    )


def run(
    seed: int,
    oracle: Oracle,
    m: int = 16,
    n_quad: int = 1024,
    delta: float = 0.05,
    lr: float = 0.01,
    lr_power: float = 0.5,
    fga_iters: int = 50,
    fga_tol: float = 1e-8,
    start_shift: float = 0.01,
    n_restarts: int = 4,
) -> None:
    """FFBO with a scalar output: FFGP surrogate with a Matern 5/2 kernel on L2 distances between
    input functions, UCB, and functional gradient ascent started from the incumbent."""
    seed_init, seed_quad = np.random.SeedSequence([seed]).spawn(2)
    generator = lambda s: torch.Generator().manual_seed(int(s.generate_state(1)[0]))  # noqa: E731
    k, d, cap, n0 = oracle.k, oracle.d, oracle.budget, oracle.n_init

    # the initial design's atoms span the search space, one block of m atoms per design function
    shape = (n0, k, m, d)
    fs = rkhs.RBFMixture.sample(shape, oracle.domain, generator=generator(seed_init))
    M = n0 * m
    atoms = rkhs.RBFMixture(
        rearrange(fs.l, "n k m d -> k (n m) d"),
        rearrange(fs.x, "n k m d -> k (n m) d"),
        rearrange(fs.a, "n k m -> k (n m)"),
        fs.domain,
    )
    theta_init = np.zeros((n0, k, M + 1))  # the first design function stays zero
    for i in range(1, n0):
        theta_init[i, :, i * m : (i + 1) * m] = fs.a[i].numpy()

    lo, hi = X_RANGE
    u = utils.sobol_sample((n_quad, d), generator(seed_quad))
    R = l2_root(atoms, utils.rescale(u, torch.tensor(lo), torch.tensor(hi)))

    Thetas = np.zeros((cap, k, M + 1))
    ys = np.zeros(cap)
    n = 0
    timer = Timer()

    def observe(theta, **diagnostics):
        nonlocal n
        y = oracle(span_function(atoms, torch.as_tensor(theta)), theta=theta, **diagnostics)
        Thetas[n], ys[n] = theta, y
        n += 1

    # a resumed run retells its saved evaluations from their logged theta and hyperparameters;
    # every step is seeded by its index
    params = np.log([1.0, 1e-2] + [1.0] * k)
    for i, (_, y) in enumerate(oracle.resume()):
        Thetas[i], ys[i] = oracle.diagnostics["theta"][i], y
        oracle.candidates[i] = span_function(atoms, torch.as_tensor(Thetas[i]))
        n += 1
    if oracle.diagnostics.get("hyper"):
        params = np.asarray(oracle.diagnostics["hyper"][-1])

    for i in range(n, n0):
        observe(theta_init[i])

    while True:
        t = n - n0 + 1
        rng = np.random.default_rng([seed, 3, n])
        # maximize g = -y, standardized (the official code works on the raw scale)
        g = -ys[:n]
        finite = np.isfinite(g)
        g = np.where(finite, g, np.min(g[finite]) if finite.any() else 0.0)
        g = (g - g.mean()) / (g.std() if g.std() > 0 else 1.0)

        # one step: hyperparameters (warm started, random restarts from rng), then the
        # acquisition from the incumbent
        def propose():
            Theta, y = torch.as_tensor(Thetas[:n]), torch.as_tensor(g)
            with timer("fit"):
                fitted = fit_hyperparameters(rng, params, Dobs(R, Theta), y, n_restarts)

            # start at the incumbent minus a small constant, as x.old.ffgp in the official code
            theta0 = Thetas[int(np.argmax(g))].copy()
            theta0[:, -1] -= start_shift
            with timer("acquisition"):
                theta, _, _ = functional_gradient_ascent(
                    torch.as_tensor(theta0),
                    Theta,
                    R,
                    torch.as_tensor(fitted),
                    y,
                    ucb_weight(t, n, delta),
                    float(lr),
                    float(lr_power),
                    int(fga_iters),
                    float(fga_tol),
                )
            return np.asarray(fitted), theta.numpy()

        params, theta = propose()
        observe(np.asarray(theta), hyper=params, **timer.pop())
