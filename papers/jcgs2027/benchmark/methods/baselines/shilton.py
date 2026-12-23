"""S3-BFO: Sequential-Subspace-Search Bayesian Functional Optimisation.

Shilton, Gupta, Rana, Venkatesh, "Sequential Subspace Search for Functional Bayesian
Optimization Incorporating Experimenter Intuition", arXiv:2009.03543 (AISTATS 2023).
Reimplemented from the paper (Algorithm 2 and the supplementary) (deviations in the paper appendix).

Every function lives on a fixed point set C of N points in the box (the paper's grid) and is
stored as its coefficients alpha on the kernel atoms kappa(., c_i), so g(x) = kappa(x, C) alpha
and its grid values are K_CC alpha. The basis draws h ~ GP(0, kappa) are drawn exactly on C
(truncated Karhunen-Loeve of K_CC) and extended off C by kriging, so every candidate, including
every affine combination b_s + sum_j lambda_j h_j, is one RBFMixture with N atoms per output.
"""

import math
from typing import Callable, NamedTuple

import numpy as np
import scipy.optimize
import torch
from jaxtyping import Float
from torch import Tensor

from alga import rkhs, utils
from alga.utils import seeded
from benchmark import X_RANGE, Oracle, Timer


def rbf(l: Float[Tensor, "... d"], x1: Float[Tensor, "... d"], x2: Float[Tensor, "... d"]) -> Float[Tensor, "..."]:
    """Squared exponential kernel exp(-0.5 sum_j (x1_j - x2_j)^2 / l_j) on points."""
    return torch.exp(-0.5 * torch.sum((x1 - x2) ** 2 / l, dim=-1))


def minimize_box(
    loss: Callable[[Tensor], Tensor],
    starts: Float[Tensor, "r p"],
    lo: Float[Tensor, "p"],
    hi: Float[Tensor, "p"],
    max_iterations: int | None = None,
) -> Float[Tensor, "p"]:
    """Best L-BFGS-B minimum of a torch loss over the box [lo, hi] from each start."""

    def value_and_grad(p: np.ndarray) -> tuple[float, np.ndarray]:
        params = torch.tensor(p, requires_grad=True)
        try:
            val = loss(params)
        except torch.linalg.LinAlgError:
            return 1e25, np.zeros_like(p)
        if not torch.isfinite(val):
            return 1e25, np.zeros_like(p)
        (grad,) = torch.autograd.grad(val, params)
        return float(val), grad.numpy()

    options = {} if max_iterations is None else {"maxiter": max_iterations}
    bounds = np.stack([lo.numpy(), hi.numpy()], axis=-1)
    results = [
        scipy.optimize.minimize(value_and_grad, s.numpy(), jac=True, method="L-BFGS-B", bounds=bounds, options=options)
        for s in starts
    ]
    best = min(results, key=lambda r: r.fun if np.isfinite(r.fun) else np.inf)
    return torch.as_tensor(best.x)


class Model(NamedTuple):
    rho: Tensor
    K_chol: Float[Tensor, "n n"]
    Ki_1: Float[Tensor, "n"]
    Ki_r: Float[Tensor, "n"]
    b: Tensor
    nu: Tensor


def factorize(K: Float[Tensor, "n n"], y: Float[Tensor, "n"]):
    """Cholesky factor and solves of K, with the trend b, the REML scale nu and its dof."""
    EPS, TINY = utils.eps(y.dtype), utils.tiny(y.dtype)
    dof = max(len(y) - 1, 1)

    # one solve for K^-1 @ 1 and K^-1 @ y, the trend b weights the observations by Ki_1
    K_chol = torch.linalg.cholesky(K)
    Ki_1, Ki_y = torch.cholesky_solve(torch.stack([torch.ones_like(y), y], dim=-1), K_chol).T
    b = Ki_1 @ y / Ki_1.sum()

    # REML scale nu, one dof spent on b, floored at the float resolution of constant observations
    Ki_r = Ki_y - b * Ki_1
    nu = (y - b) @ Ki_r / dof
    resolution = EPS * float(torch.max(torch.abs(y)))
    nu = torch.clamp(nu, min=max(resolution**2, TINY))
    return K_chol, Ki_1, Ki_r, b, nu, dof


def reml_loglikelihood(K: Float[Tensor, "n n"], y: Float[Tensor, "n"]) -> Tensor:
    """REML likelihood: trend integrated out under a flat prior, scale nu concentrated."""
    K_chol, Ki_1, _, _, nu, dof = factorize(K, y)
    logdetK = 2.0 * torch.sum(torch.log(torch.diagonal(K_chol))) + torch.log(Ki_1.sum())
    return -0.5 * (dof * torch.log(nu) + logdetK)


def point_set(generator: torch.Generator, d: int, n_points: int, lengthscale: float) -> Float[Tensor, "n d"]:
    """The paper's even grid of cell centres, rho points per axis with rho^d <= n_points (rho <= 100,
    the paper's N = 100 in 1-d). When such a grid is coarser than the kappa lengthscale (high d),
    fall back to n_points scrambled Sobol points."""
    lo, hi = X_RANGE
    rho = min(100, int(math.floor(n_points ** (1 / d) + 1e-9)))
    if (hi - lo) / rho <= lengthscale:
        axis = lo + (hi - lo) * (torch.arange(rho, dtype=utils.DTYPE) + 0.5) / rho
        grid = torch.meshgrid(*[axis] * d, indexing="ij")
        return torch.stack(grid, dim=-1).reshape(-1, d)
    return utils.rescale(utils.sobol_sample((n_points, d), generator), lo, hi)


def karhunen_loeve(C: Float[Tensor, "n d"], l: Float[Tensor, "d"], tol: float) -> Float[Tensor, "n r"]:
    """W with K_CC ~ V diag(s) V^T, W = V diag(s^-1/2) on the eigenpairs with s > tol * max(s).
    A draw h ~ GP(0, kappa) on C is h_C = K_CC W z, z ~ N(0, I_r), with coefficients alpha = W z."""
    K = rbf(l, C[:, None], C[None])
    s, V = torch.linalg.eigh(K)
    keep = s > tol * s.max()
    return V[:, keep] / torch.sqrt(s[keep])


def beta_ucb(t: int, d: int, delta: float) -> float:
    """GP-UCB beta_t of Brochu, Cora, de Freitas (2010), page 16, with nu = 1:
    2 log(t^(d/2 + 2) pi^2 / (3 delta)), t counting inner-loop iterations from 1."""
    return 2.0 * math.log(t ** (d / 2 + 2) * math.pi**2 / (3 * delta))


def fit_gp(generator: torch.Generator, d2: Float[Tensor, "n n"], y: Float[Tensor, "n"], restarts: int = 2) -> Model:
    """Max-likelihood fit of the L2-SE kernel exp(-rho ||g - g'||^2 / 2) + nugget. Scale and
    constant trend are concentrated out (REML, factorize)."""
    n = len(y)
    off_diagonal = d2[~torch.eye(n, dtype=torch.bool)]
    rho_scale = 1 / max(float(off_diagonal.mean()) if n > 1 else 0.0, utils.tiny(d2.dtype))
    lo = torch.log(torch.tensor([1e-3, 1e-6]))  # rho / rho_scale, nugget
    hi = torch.log(torch.tensor([1e3, 1e0]))
    scale = torch.tensor([rho_scale, 1.0])

    def covariance(log_params: Tensor) -> Tensor:
        rho, g = torch.exp(log_params) * scale
        return torch.exp(-0.5 * rho * torch.clamp(d2, min=0.0)) + g * torch.eye(n)

    loss = lambda p: -reml_loglikelihood(covariance(p), y)  # noqa: E731
    starts = lo + (hi - lo) * torch.rand(restarts, 2, generator=generator)
    log_params = minimize_box(loss, starts, lo, hi, max_iterations=50)
    K_chol, Ki_1, Ki_r, b, nu, _ = factorize(covariance(log_params), y)
    return Model(torch.exp(log_params[0]) * rho_scale, K_chol, Ki_1, Ki_r, b, nu)


def predict(model: Model, d2: Float[Tensor, "... n"]) -> tuple[Float[Tensor, "..."], Float[Tensor, "..."]]:
    """Posterior mean and standard deviation of f (no nugget) at functions with squared L2
    distances d2 to the observations, the constant trend's uncertainty included."""
    rho, K_chol, Ki_1, Ki_r, b, nu = model
    k = torch.exp(-0.5 * rho * torch.clamp(d2, min=0.0))
    Ki_k = torch.cholesky_solve(k.unsqueeze(-1), K_chol).squeeze(-1)
    trend = 1.0 - k @ Ki_1
    var = 1.0 - torch.sum(k * Ki_k, dim=-1) + trend**2 / torch.sum(Ki_1)
    return b + k @ Ki_r, utils.safe_sqrt(nu * var)


def minimise_lcb(
    generator: torch.Generator,
    model: Model,
    c: Float[Tensor, "n"],
    p: Float[Tensor, "n q"],
    Q: Float[Tensor, "q q"],
    sqrt_beta: float,
    lam_max: float,
    n_random: int = 1024,
    n_local: int = 8,
) -> Float[Tensor, "q"]:
    """argmin over lambda in [-lam_max, lam_max]^q of mu - sqrt(beta) sigma (GP-UCB on -f).
    Squared distances to the observations are quadratic in lambda: c + 2 p lambda + lambda Q lambda."""
    q = Q.shape[0]

    def lcb(lam: Float[Tensor, "... q"]) -> Float[Tensor, "..."]:
        d2 = c + 2 * lam @ p.T + torch.einsum("...a,ab,...b->...", lam, Q, lam)[..., None]
        mu, sigma = predict(model, d2)
        return mu - sqrt_beta * sigma

    lams = lam_max * (2 * torch.rand(n_random, q, generator=generator) - 1)
    with torch.no_grad():
        vals = lcb(lams)
    starts = lams[torch.argsort(vals)[:n_local]]
    bound = torch.full((q,), lam_max)
    return minimize_box(lcb, starts, -bound, bound)


def run(
    seed: int,
    oracle: Oracle,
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
    GP-UCB with Brochu's beta_t. lam_max, n_points, delta and kl_tol are ours (deviations in the paper appendix)."""
    k, d = oracle.k, oracle.d
    lo, hi = X_RANGE
    ell = kappa_lengthscale * (hi - lo)  # paper's lengthscale is on A = [0, 1]
    C = point_set(seeded(seed, 0), d, n_points, ell)
    N = len(C)
    l = torch.full((d,), ell**2)
    W = karhunen_loeve(C, l, kl_tol)  # (N, r)
    K_CC = rbf(l, C[:, None], C[None])
    K_CC_W = K_CC @ W  # (N, r)
    w = (hi - lo) ** d / N  # quadrature weight tau^m of the grid approximation of the L2 norm

    atoms_l = l.expand(k, N, d)
    atoms_x = C.expand(k, N, d)
    to_mixture = lambda alpha: rkhs.RBFMixture(atoms_l, atoms_x, alpha, oracle.domain)  # noqa: E731
    draws = seeded(seed, 1)

    def draw(n: int) -> tuple[Float[Tensor, "n k N"], Float[Tensor, "n k N"]]:
        """n functions from GP(0, kappa) (independent per output): coefficients and grid values."""
        z = torch.randn(n, k, W.shape[1], generator=draws)
        return z @ W.T, z @ K_CC_W.T

    # all observations: coefficients, grid values, values, squared L2 distances between them
    A: list[Tensor] = []
    G: list[Tensor] = []
    y: list[float] = []
    D2 = np.zeros((oracle.budget, oracle.budget))
    timer = Timer()

    def observe(alpha: Tensor, g: Tensor, **diagnostics) -> None:
        value = oracle(to_mixture(alpha), **diagnostics)  # raises BudgetExhausted when done
        record(alpha, g, value)

    def record(alpha: Tensor, g: Tensor, value: float) -> None:
        i = len(y)
        A.append(alpha)
        G.append(g)
        y.append(value)
        D2[i, : i + 1] = D2[: i + 1, i] = w * torch.sum((torch.stack(G) - g) ** 2, dim=(1, 2)).numpy()

    # a resumed run retells its saved evaluations (grid values g = K_CC alpha) and replays the
    # draws, so subspaces, origins and seeds are those of an uninterrupted run
    for u, value in oracle.resume():
        record(u.a, u.a @ K_CC, value)

    # D_[0]: n_init draws from GP(0, kappa) before the outer loop (supplementary, caching section),
    # the first set to zero
    design = draw(oracle.n_init)
    for values in design:
        values[0] = 0.0
    for i, (alpha, g) in enumerate(zip(*design)):
        if i >= len(y):
            observe(alpha, g)

    s = 0
    while True:  # outer loop, s = 0, 1, ... until the budget is spent
        first = oracle.n_init + s * inner_budget
        s += 1
        best = int(np.nanargmin(y[:first]))
        b_alpha, b_g = A[best], G[best]  # origin b_s = best solution so far
        h_alpha, h_g = draw(subspace_dim)  # (q, k, N)
        if first + inner_budget <= len(y):
            continue  # a resumed subspace already explored

        # squared distances from b_s + lambda h to the observations, as a quadratic in lambda
        Hf = h_g.reshape(subspace_dim, -1)
        Q = w * Hf @ Hf.T
        for t in range(1, inner_budget + 1):  # inner loop: GP-UCB on U_s, model on D_[s] u D_s
            n = oracle.n
            if first + t - 1 < n:
                continue  # resumed
            # non finite evaluations are left out of the model
            finite = torch.from_numpy(np.isfinite(y))
            diff = (b_g - torch.stack(G)[finite]).reshape(int(finite.sum()), -1)
            c = w * torch.sum(diff**2, dim=1)
            p = w * diff @ Hf.T
            sqrt_beta = math.sqrt(beta_ucb(t, subspace_dim, delta))

            def propose() -> np.ndarray:
                d2 = torch.from_numpy(D2[:n, :n])[finite][:, finite]
                with timer("fit"):
                    model = fit_gp(seeded(seed, 2, n), d2, torch.tensor(y)[finite])
                with timer("acquisition"):
                    return minimise_lcb(seeded(seed, 3, n), model, c, p, Q, sqrt_beta, lam_max).numpy()

            lam = torch.from_numpy(propose())
            observe(
                b_alpha + torch.tensordot(lam, h_alpha, 1),
                b_g + torch.tensordot(lam, h_g, 1),
                **timer.pop(),
            )
