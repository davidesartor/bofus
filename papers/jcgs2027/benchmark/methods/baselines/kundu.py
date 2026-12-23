"""Kundu & Wycoff, "Active Subspaces in Infinite Dimension", AISTATS 2026, Section 6.3: subspace BO.

kundu_rand searches g(c) = sum_i c_i q_i on the box c in [-rad, rad]^R with Ax, where the q_i
are R random functions drawn from rho (the "Rand" method, after Vellanki et al. 2019).

H is L2([-1, 1]^d)^k with the inner product of alga.rkhs.inner (L2 on the box, up to a
constant factor that cancels in every projection below).
"""

import logging
import warnings
from unittest import mock

import numpy as np
import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from alga import rkhs
from benchmark import Oracle, Timer


# ---------------------------------------------------------------------------------------------
# function-space helpers
# ---------------------------------------------------------------------------------------------


def sample_rho(generator: torch.Generator, oracle: Oracle, n: int, m: int) -> rkhs.RBFMixture:
    """n iid draws from rho, the function-space prior, shape (n, k, m, d)."""
    shape = (n, oracle.k, m, oracle.d)
    return rkhs.RBFMixture.sample(shape, oracle.domain, generator=generator)


def gram(f1: rkhs.RBFMixture, f2: rkhs.RBFMixture) -> Float[Tensor, "n1 n2"]:
    """L2(box)^k inner products <f1_i, f2_j> for f1 (n1, k, m1, d) and f2 (n2, k, m2, d)."""
    with torch.no_grad():
        return rkhs.inner(f1.unsqueeze(-2), f2.unsqueeze(-3), None).sum(-1)


def coordinates(Q: rkhs.RBFMixture, M: rkhs.RBFMixture) -> np.ndarray:
    """Coefficients of the L2 projections of M onto span(Q): (Q*Q)^-1 Q*M, shape (n_M, K)."""
    QQ = np.asarray(gram(Q, Q))
    QM = np.asarray(gram(Q, M))
    return np.linalg.lstsq(QQ, QM, rcond=None)[0].T


def combine(Q: rkhs.RBFMixture, c: Float[Tensor, "K"]) -> rkhs.RBFMixture:
    """sum_i c_i q_i for Q of shape (K, k, m, d), as one mixture (k, K m, d)."""
    return rkhs.RBFMixture(
        rearrange(Q.l, "K k m d -> k (K m) d"),
        rearrange(Q.x, "K k m d -> k (K m) d"),
        rearrange(c[:, None, None] * Q.a, "K k m -> k (K m)"),
        Q.domain,
    )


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
    from ax import Client, RangeParameterConfig
    from ax.generation_strategy.generator_spec import GeneratorSpec

    # Ax gives every module its own INFO logger, quiet them all
    for name in list(logging.root.manager.loggerDict):
        if name == "ax" or name.startswith("ax."):
            logging.getLogger(name).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", module=r"(ax|botorch|gpytorch|linear_operator)\b.*")
    torch.manual_seed(seed)

    K = X_init.shape[1]
    names = [f"x{p}" for p in range(K)]
    finite: list[float] = []
    timer = Timer()

    def fed(y: float) -> float:
        """What Ax is told: the authors feed failed evaluations the worst value seen (NA_VAL = max fM)."""
        if np.isfinite(y):
            finite.append(y)
            return y
        return max(finite) if finite else 0.0

    def objective(params: dict, **diagnostics) -> float:
        c = torch.tensor([params[n] for n in names])
        return fed(oracle(combine(Q, c), coords=c.numpy(), **diagnostics))  # raises BudgetExhausted when done

    # a resumed run retells its saved evaluations from their logged coordinates
    resumed = oracle.resume()
    X_seen = [np.asarray(c) for c in oracle.diagnostics.get("coords", [])[: len(resumed)]]
    y_seen = [fed(y) for _, y in resumed]

    # initial design first: it is charged to the oracle whatever Ax does next
    for x in X_init[len(X_seen) :]:
        X_seen.append(x)
        y_seen.append(objective(dict(zip(names, map(float, x)))))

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
    for x, y in zip(X_seen, y_seen):
        trial = client.attach_trial(parameters=dict(zip(names, map(float, x))))
        client.complete_trial(trial_index=trial, raw_data={"obj": float(y)})

    # Ax fits its model inside get_next_trials: time GeneratorSpec.fit apart from the rest
    fit = GeneratorSpec.fit

    def timed_fit(*args, **kwargs):
        with timer("fit"):
            return fit(*args, **kwargs)

    with mock.patch.object(GeneratorSpec, "fit", timed_fit):
        while True:
            with timer("acquisition"):
                ((trial, params),) = client.get_next_trials(max_trials=1).items()
            diagnostics = timer.pop()
            diagnostics["acquisition_time"] -= diagnostics["fit_time"]
            y = objective(params, **diagnostics)
            client.complete_trial(trial_index=trial, raw_data={"obj": float(y)})


def radius(coords: np.ndarray, scale: float) -> float:
    """Half-width of the search box: scale times the largest |coefficient| over the pool."""
    return float(scale * np.max(np.abs(coords)))




def run_rand(
    seed: int,
    oracle: Oracle,
    R: int = 4,
    m: int = 16,
    n_pool: int = 10_000,
    rad_scale: float = 1.5,
) -> None:
    """Rand: q_1..q_R ~ rho, initial design = projections of n_init draws from rho.

    R: subspace dimension (the paper uses 2, 4 or 10 per problem, set from the ASM spectrum).
    m: atoms per draw from rho (the harness prior, as random_prior).
    n_pool: free draws from rho that the basis, the initial design and the box radius come from.
    rad_scale: box half-width over the largest |coefficient| of the pool (paper: 1.5).
    """
    seed_pool, seed_np, seed_ax = np.random.SeedSequence([seed]).spawn(3)
    rng = np.random.default_rng(seed_np)
    generator = torch.Generator().manual_seed(int(seed_pool.generate_state(1)[0]))

    pool = sample_rho(generator, oracle, n_pool, m)
    inds_start = rng.choice(n_pool, oracle.n_init, replace=False)
    u_inds = rng.choice(n_pool, R, replace=False)  # independent of inds_start, as in bo.py
    Q = pool[torch.as_tensor(u_inds)]
    coords = coordinates(Q, pool)
    X_init = coords[inds_start]
    X_init[0] = 0.0  # the zero function first
    ax_loop(oracle, Q, X_init, radius(coords, rad_scale), int(seed_ax.generate_state(1)[0] % 2**31))

