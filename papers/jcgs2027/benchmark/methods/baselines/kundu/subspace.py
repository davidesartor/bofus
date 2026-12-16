"""Bayesian optimization in a K-dimensional subspace of function space, after
Kundu & Wycoff, "Active Subspaces in Infinite Dimension", AISTATS 2026, Section 6.3.

The search is over g(c) = sum_i c_i q_i on the box c in [-rad, rad]^K with Ax, where the q_i
are K random functions drawn from rho (the "Rand" method, after Vellanki et al. 2019).

H is L2([-1, 1]^d)^k with the inner product of alga.rkhs.inner (L2 on the box, up to a
constant factor that cancels in every projection below).
"""

import logging
import warnings

import numpy as np
import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from alga import rkhs
from benchmark import X_RANGE, Oracle


# ---------------------------------------------------------------------------------------------
# function-space helpers
# ---------------------------------------------------------------------------------------------


def sample_rho(generator: torch.Generator, oracle: Oracle, n: int, m: int) -> rkhs.RBFMixture:
    """n iid draws from rho, the function-space prior, shape (n, k, m, d)."""
    shape = (n, oracle.k, m, oracle.d)
    return rkhs.RBFMixture.sample(shape, X_RANGE, periodic=oracle.periodic, generator=generator)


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
    return Q.replace(
        l=rearrange(Q.l, "K k m d -> k (K m) d"),
        x=rearrange(Q.x, "K k m d -> k (K m) d"),
        a=rearrange(c[:, None, None] * Q.a, "K k m -> k (K m)"),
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

    # Ax gives every module its own INFO logger, quiet them all
    for name in list(logging.root.manager.loggerDict):
        if name == "ax" or name.startswith("ax."):
            logging.getLogger(name).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", module=r"(ax|botorch|gpytorch|linear_operator)\b.*")
    torch.manual_seed(seed)

    K = X_init.shape[1]
    names = [f"x{p}" for p in range(K)]
    finite: list[float] = []

    def objective(params: dict) -> float:
        c = torch.tensor([params[n] for n in names])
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

    # resumed runs attach the recorded trials instead of asking Ax again; Ax's own randomness
    # then differs from an uninterrupted run, so a resumed run is a fresh draw from there on
    asked: dict[str, int] = {}

    def ask() -> dict:
        ((asked["trial"], params),) = client.get_next_trials(max_trials=1).items()
        return params

    while True:
        asked.clear()
        params = oracle.cached("trial", ask)
        trial = asked["trial"] if asked else client.attach_trial(parameters=params)
        client.complete_trial(trial_index=trial, raw_data={"obj": float(objective(params))})


def radius(coords: np.ndarray, scale: float) -> float:
    """Half-width of the search box: scale times the largest |coefficient| over the pool."""
    return float(scale * np.max(np.abs(coords)))

