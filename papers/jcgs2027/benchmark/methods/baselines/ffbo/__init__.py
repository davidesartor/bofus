"""FFBO: Function-on-Function Bayesian Optimization (Huang, Xu, Jiang, Zhang, AAAI 2026),
specialized to scalar outputs. Reimplemented from the paper and the authors' R scripts, see README.md.
"""

import math

import numpy as np
import torch
from einops import rearrange

from alga import rkhs, utils
from benchmark import X_RANGE, Oracle

from . import ffgp

# hyperparameter boxes of the official code, lower.th / upper.th (tau.y drops out, see README)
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
    params, _ = ffgp.fit_hyperparameters(starts, bounds, D, y)
    return params if np.all(np.isfinite(params)) else np.asarray(warm)


def ucb_weight(t: int, n: int, delta: float) -> float:
    """beta_t / n^2 with beta_t = 2 log(t^2 pi^2 / 3) sqrt(log(2 / delta)), official ucb.ffgp."""
    return (
        2.0
        * math.log(t**2 * math.pi**2 / 3.0)
        * math.sqrt(math.log(2.0 / delta))
        / n**2
    )


def run(
    seed: int,
    oracle: Oracle,
    m: int = 8,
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
    seed_init, seed_quad, seed_fit = np.random.SeedSequence([seed]).spawn(3)
    generator = lambda s: torch.Generator().manual_seed(int(s.generate_state(1)[0]))  # noqa: E731
    rng = np.random.default_rng(seed_fit)
    k, d, cap, n0 = oracle.k, oracle.d, oracle.budget, oracle.n_init

    # the initial design's atoms span the search space, one block of m atoms per design function
    shape = (n0, k, m, d)
    fs = rkhs.RBFMixture.sample(shape, X_RANGE, periodic=oracle.periodic, generator=generator(seed_init))
    M = n0 * m
    atoms = fs.replace(
        l=rearrange(fs.l, "n k m d -> k (n m) d"),
        x=rearrange(fs.x, "n k m d -> k (n m) d"),
        a=rearrange(fs.a, "n k m -> k (n m)"),
    )
    theta_init = np.zeros((n0, k, M + 1))
    for i in range(n0):
        theta_init[i, :, i * m : (i + 1) * m] = fs.a[i].numpy()

    lo, hi = X_RANGE
    u = utils.latin_hypercube_sample((n_quad, d), generator(seed_quad))
    R = ffgp.l2_root(atoms, utils.rescale(u, torch.tensor(lo), torch.tensor(hi)))

    Thetas = np.zeros((cap, k, M + 1))
    ys = np.zeros(cap)
    n = 0

    def observe(theta):
        nonlocal n
        y = oracle(ffgp.span_function(atoms, torch.as_tensor(theta)))
        Thetas[n], ys[n] = theta, y
        n += 1

    for i in range(n0):
        observe(theta_init[i])

    params = np.log([1.0, 1e-2] + [1.0] * k)
    t = 0
    while True:
        t += 1
        # maximize g = -y, standardized (the official code works on the raw scale)
        g = -ys[:n]
        finite = np.isfinite(g)
        g = np.where(finite, g, np.min(g[finite]) if finite.any() else 0.0)
        g = (g - g.mean()) / (g.std() if g.std() > 0 else 1.0)

        # one step: hyperparameters (warm started, random restarts from rng), then the
        # acquisition from the incumbent; resumed runs replay the recorded steps
        def propose():
            Theta, y = torch.as_tensor(Thetas[:n]), torch.as_tensor(g)
            fitted = fit_hyperparameters(rng, params, ffgp.Dobs(R, Theta), y, n_restarts)

            # start at the incumbent minus a small constant, as x.old.ffgp in the official code
            theta0 = Thetas[int(np.argmax(g))].copy()
            theta0[:, -1] -= start_shift
            theta, _, _ = ffgp.functional_gradient_ascent(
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
            return np.asarray(fitted), theta.numpy(), rng.bit_generator.state

        params, theta, rng.bit_generator.state = oracle.cached("step", propose)
        observe(np.asarray(theta))
