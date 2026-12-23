"""Bayesian Functional Optimization (BFO), Vien, Zimmermann & Toussaint, AAAI 2018.
https://doi.org/10.1609/aaai.v32i1.11830

Reimplemented from the paper; defaults and deviations are in the paper appendix.

Candidates live in the RKHS H_k of the RBF kernel k(x, x') = exp(-|x - x'|^2 / (2 l1)), as
h = sum_i alpha_i k(z_i, .), one component function per output. A GP over H_k^K with the
functional RBF kernel K(h, g) = s2 exp(-|h - g|_H^2 / (2 l2)) models the objective. The
acquisition functional is maximized by functional gradient ascent h <- h + a_l (Du|h - lam h)
from random h{0} (multi-start); iterates stay in the span of the support centres of h{0} and of
all evaluated functions. The best iterate is sparsified to m centres by kernel matching pursuit
(with back-fitting) and evaluated.
"""

import math
from typing import Callable

import numpy as np
import scipy.optimize
import torch
from botorch.acquisition.analytic import _log_ei_helper
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

import alga
from alga import rkhs
from alga.utils import seeded
from benchmark import X_RANGE, Oracle, Timer

JITTER = 1e-10


def _k(z1: Float[Tensor, "... n d"], z2: Float[Tensor, "... p d"], l1: Float[Tensor, "d"]) -> Float[Tensor, "... n p"]:
    """RKHS kernel k(z, z') = exp(-0.5 sum_j (z_j - z'_j)^2 / l1_j) on centre sets."""
    diff = z1[..., :, None, :] - z2[..., None, :, :]
    return torch.exp(-0.5 * torch.sum(diff**2 / l1, dim=-1))


def minimize_box(
    loss: Callable[[Tensor], Tensor],
    starts: Float[Tensor, "r p"],
    lo: Float[Tensor, "p"],
    hi: Float[Tensor, "p"],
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

    bounds = np.stack([lo.numpy(), hi.numpy()], axis=-1)
    results = [
        scipy.optimize.minimize(value_and_grad, s.numpy(), jac=True, method="L-BFGS-B", bounds=bounds)
        for s in starts
    ]
    best = min(results, key=lambda r: r.fun if np.isfinite(r.fun) else np.inf)
    return torch.as_tensor(best.x)


# ---------------------------------------------------------------- GP over functions


def _covariance(log_params: Float[Tensor, "3"], D2: Float[Tensor, "n n"]) -> Float[Tensor, "n n"]:
    l2, s2, g = torch.exp(log_params)
    return s2 * torch.exp(-0.5 * D2 / l2) + (g + JITTER) * torch.eye(len(D2))


def _fit_gp(generator: torch.Generator, D2: Float[Tensor, "n n"], y: Float[Tensor, "n"], restarts: int):
    """Maximum marginal likelihood of (l2, s2, g) for K = s2 exp(-D2 / (2 l2)) + g I, zero mean."""
    off = ~torch.eye(len(y), dtype=torch.bool) & (D2 > 0)
    med = float(torch.quantile(D2[off], 0.5)) if off.any() else 1.0
    lo = torch.tensor([math.log(med) + math.log(1e-2), math.log(5e-2), math.log(1e-6)])
    hi = torch.tensor([math.log(med) + math.log(1e2), math.log(2e1), math.log(1.0)])

    def nll(p: Tensor) -> Tensor:
        L = torch.linalg.cholesky(_covariance(p, D2))
        a = torch.cholesky_solve(y[:, None], L)[:, 0]
        return 0.5 * y @ a + torch.sum(torch.log(torch.diagonal(L)))

    starts = lo + (hi - lo) * torch.rand(restarts, 3, generator=generator)
    starts[0] = (lo + hi) / 2
    log_params = minimize_box(nll, starts, lo, hi)
    l2, s2, _ = torch.exp(log_params)
    L = torch.linalg.cholesky(_covariance(log_params, D2))
    return l2, s2, L, torch.cholesky_solve(y[:, None], L)[:, 0]


# ---------------------------------------------------------------- one BO step


@torch.no_grad()
def _propose(
    generator: torch.Generator,
    X: Float[Tensor, "k n m d"],  # centres of the evaluated functions
    A: Float[Tensor, "k n m"],  # their coefficients
    y: Float[Tensor, "n"],  # observed values (minimized)
    l1: Float[Tensor, "d"],
    x_range: tuple[float, float],
    beta: float,
    step_size: float,
    lam: float,
    *,
    m: int,
    n_atoms: int,
    restarts: int,
    steps: int,
    acquisition: str,
    gp_restarts: int,
    timer: Timer,
):
    k, n, _, d = X.shape

    # Gram of all observed support centres, and inner products / distances between observations
    Zo = rearrange(X, "k n m d -> k (n m) d")
    Goo = _k(Zo, Zo, l1)  # (k, nm, nm)
    Go_blocks = rearrange(Goo, "k (s a) (t b) -> k s a t b", s=n, t=n)
    F = torch.einsum("csa,csatb,ctb->st", A, Go_blocks, A)  # <h_s, h_t>_H summed over outputs
    obs_n2 = torch.diagonal(F)
    D2 = torch.clamp(obs_n2[:, None] + obs_n2[None, :] - 2 * F, min=0.0)

    # GP on standardized values, minimization
    sd_y = float(y.std(correction=0))
    ys = (y - y.mean()) / (sd_y if sd_y > 0 else 1.0)
    with torch.enable_grad(), timer("fit"):
        l2, s2, L, alpha = _fit_gp(generator, D2, ys, gp_restarts)
    y_best = ys.min()

    def acq_of_d2(d2: Float[Tensor, "n"]) -> Tensor:
        kt = s2 * torch.exp(-0.5 * d2 / l2)
        mu = kt @ alpha
        v = torch.linalg.solve_triangular(L, kt[:, None], upper=False)[:, 0]
        sigma = torch.sqrt(torch.clamp(s2 - v @ v, min=1e-12))
        if acquisition == "ei":
            return _log_ei_helper((y_best - mu) / sigma) + torch.log(sigma)
        if acquisition == "ucb":  # maximize the negated lower confidence bound
            return -(mu - math.sqrt(beta) * sigma)
        raise ValueError(f"unknown acquisition {acquisition!r}")

    def value_and_grad(d2: Float[Tensor, "n"]) -> tuple[float, Float[Tensor, "n"]]:
        with torch.enable_grad():
            d2 = d2.clone().requires_grad_(True)
            u = acq_of_d2(d2)
            (s,) = torch.autograd.grad(u, d2)
        return float(u), s

    # random starting functions h{0}, N centres each, per restart
    lo, hi = x_range
    Zi = lo + (hi - lo) * torch.rand(restarts, k, n_atoms, d, generator=generator)
    wi0 = torch.randn(restarts, k, n_atoms, generator=generator) * math.sqrt((m + 1) / n_atoms)

    def search(Zi: Float[Tensor, "k N d"], wi0: Float[Tensor, "k N"]):
        Goi = _k(Zo, Zi, l1)  # (k, nm, N)
        Gii = _k(Zi, Zi, l1)  # (k, N, N)

        def matvec(wo, wi):
            Gwo = torch.einsum("cij,cj->ci", Goo, wo) + torch.einsum("cij,cj->ci", Goi, wi)
            Gwi = torch.einsum("cji,cj->ci", Goi, wo) + torch.einsum("cij,cj->ci", Gii, wi)
            return Gwo, Gwi

        def evaluate(wo, wi) -> Float[Tensor, "n"]:
            Gwo, Gwi = matvec(wo, wi)
            hn2 = torch.sum(wo * Gwo) + torch.sum(wi * Gwi)
            ip = torch.einsum("ctj,ctj->t", A, Gwo.reshape(k, n, m))
            return torch.clamp(obs_n2 + hn2 - 2 * ip, min=0.0)

        wo = torch.zeros(k, n * m)
        wi = wi0
        best_u, best_wo, best_wi = -math.inf, wo, wi
        for l in range(steps):
            u, s = value_and_grad(evaluate(wo, wi))
            if u > best_u:
                best_u, best_wo, best_wi = u, wo, wi
            # functional gradient of u - lam/2 |h|^2:  sum_t s_t (2 h - 2 h_t) - lam h
            c = 2 * torch.sum(s) - lam
            go = c * wo - 2 * rearrange(s[None, :, None] * A, "k n m -> k (n m)")
            gi = c * wi
            Ggo, Ggi = matvec(go, gi)
            gnorm = math.sqrt(max(float(torch.sum(go * Ggo) + torch.sum(gi * Ggi)), 0.0))
            a = step_size * math.sqrt(float(l2)) / (max(gnorm, 1e-30) * math.sqrt(l + 1.0))
            a = a if math.isfinite(a) and gnorm > 0 else 0.0
            wo, wi = wo + a * go, wi + a * gi
        u_last = float(acq_of_d2(evaluate(wo, wi)))
        if u_last > best_u:
            best_u, best_wo, best_wi = u_last, wo, wi
        return best_u, best_wo, best_wi

    searches = [search(Zi[r], wi0[r]) for r in range(restarts)]
    us = torch.tensor([u for u, _, _ in searches])
    r = int(torch.argmax(torch.where(torch.isfinite(us), us, -math.inf)))
    _, wo, wi = searches[r]
    w = torch.cat([wo, wi], dim=-1)  # (k, nm + N)
    Z = torch.cat([Zo, Zi[r]], dim=1)  # (k, nm + N, d)
    sparse = [_kmp(Z[c], w[c], l1, m) for c in range(k)]
    centres = torch.stack([z for z, _ in sparse])
    coefs = torch.stack([b for _, b in sparse])
    return centres, coefs, us[r]


def _kmp(Z: Float[Tensor, "p d"], w: Float[Tensor, "p"], l1: Float[Tensor, "d"], m: int):
    """Kernel matching pursuit with back-fitting (Vincent & Bengio 2002) in the RKHS norm:
    greedily pick m dictionary centres (the support of h) and refit their coefficients by
    projecting h onto their span after every pick.
    """
    hz = _k(Z, Z, l1) @ w  # h(z) = <h, k(z, .)>
    r = hz
    sel: list[int] = []
    for _ in range(m):
        score = r**2
        score[sel] = -math.inf
        sel.append(int(torch.argmax(score)))
        S = Z[sel]
        beta = torch.linalg.solve(_k(S, S, l1) + JITTER * torch.eye(len(sel)), hz[sel])
        r = hz - _k(Z, S, l1) @ beta
    return Z[sel], beta


# ---------------------------------------------------------------- driver


def run(
    seed: int,
    oracle: Oracle,
    m: int = 16,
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

    # RKHS bandwidth l1: the coverage lengthscale of our prior for m atoms (shared basis rule)
    l1 = alga.spaces.fixed_basis(seed, d, k, m, oracle.domain).l[0, 0]

    timer = Timer()
    Xs: list[Tensor] = []
    As: list[Tensor] = []
    ys: list[float] = []

    def evaluate(x: Float[Tensor, "k m d"], a: Float[Tensor, "k m"], **diagnostics) -> None:
        u = rkhs.RBFMixture(l1.expand(x.shape), x, a, oracle.domain)
        y = oracle(u, **diagnostics)  # raises BudgetExhausted when done
        Xs.append(x)
        As.append(a)
        ys.append(y)

    # initial design: our prior's centres and amplitudes, re-expressed in H_k (bandwidth l1)
    # a resumed run retells its saved evaluations; every step is seeded by its index
    for u, y in oracle.resume():
        Xs.append(u.x)
        As.append(u.a)
        ys.append(y)
    shape = (oracle.n_init, k, m, d)
    design = rkhs.RBFMixture.sample(shape, oracle.domain, generator=seeded(seed, 2))
    design.a[0] = 0.0  # the zero function first
    for i in range(len(ys), oracle.n_init):
        evaluate(design.x[i], design.a[i])

    while True:
        n = len(ys)
        # GP-UCB schedule (Srinivas et al. 2012) with n = d, as quoted in the paper
        beta = ucb_nu * 2 * math.log(n ** (d / 2 + 2) * math.pi**2 / (3 * ucb_delta))

        def propose() -> tuple[np.ndarray, np.ndarray]:
            # non finite evaluations are left out of the model
            finite = torch.from_numpy(np.isfinite(ys))
            centres, coefs, _ = _propose(
                seeded(seed, 3, n),
                rearrange(torch.stack(Xs)[finite], "n k m d -> k n m d"),
                rearrange(torch.stack(As)[finite], "n k m -> k n m"),
                torch.tensor(ys)[finite],
                l1,
                X_RANGE,
                beta,
                step_size,
                lam,
                m=m,
                n_atoms=n_atoms,
                restarts=restarts,
                steps=steps,
                acquisition=acquisition,
                gp_restarts=gp_restarts,
                timer=timer,
            )
            return centres.numpy(), coefs.numpy()

        with timer("acquisition"):
            centres, coefs = propose()
        diagnostics = timer.pop()
        diagnostics["acquisition_time"] -= diagnostics["fit_time"]
        evaluate(torch.from_numpy(centres), torch.from_numpy(coefs), **diagnostics)
