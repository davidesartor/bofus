"""Bayesian optimization in a K-dimensional subspace of function space, after
Kundu & Wycoff, "Active Subspaces in Infinite Dimension", AISTATS 2026, Section 6.3.

The search is over g(c) = sum_i c_i q_i on the box c in [-rad, rad]^K with Ax, where the q_i
are K random functions drawn from rho (the "Rand" method, after Vellanki et al. 2019).

H is L2([-1, 1]^d)^k with the inner product of alga.rkhs.inner (L2 on the box, up to a
constant factor that cancels in every projection below).
"""

import logging
import warnings

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, Float, Key

from alga import rkhs
from benchmark import X_RANGE, Oracle


# ---------------------------------------------------------------------------------------------
# function-space helpers
# ---------------------------------------------------------------------------------------------


def sample_rho(key: Key, oracle: Oracle, n: int, m: int) -> rkhs.RBFMixture:
    """n iid draws from rho, the function-space prior, shape (n, k, m, d)."""
    return rkhs.RBFMixture.sample(key, (n, oracle.k, m, oracle.d), X_RANGE, periodic=oracle.periodic)


def take(f: rkhs.RBFMixture, idx) -> rkhs.RBFMixture:
    return jax.tree.map(lambda z: z[idx], f)


def gram(
    f1: rkhs.RBFMixture, f2: rkhs.RBFMixture, batch_size: int = 32
) -> Float[Array, "n1 n2"]:
    """L2(box)^k inner products <f1_i, f2_j> for f1 (n1, k, m1, d) and f2 (n2, k, m2, d)."""

    def one(a: rkhs.RBFMixture, b: rkhs.RBFMixture):
        # a (k, m1, d), b (k, m2, d): sum of the k component inner products
        return jnp.sum(rkhs.inner(a, b, None))

    row = jax.vmap(one, in_axes=(None, 0))  # one f1_i against every f2_j
    return jax.lax.map(lambda a: row(a, f2), f1, batch_size=batch_size)


def coordinates(Q: rkhs.RBFMixture, M: rkhs.RBFMixture) -> np.ndarray:
    """Coefficients of the L2 projections of M onto span(Q): (Q*Q)^-1 Q*M, shape (n_M, K)."""
    QQ = np.asarray(gram(Q, Q))
    QM = np.asarray(gram(Q, M))
    return np.linalg.lstsq(QQ, QM, rcond=None)[0].T


def combine(Q: rkhs.RBFMixture, c: Float[Array, "K"]) -> rkhs.RBFMixture:
    """sum_i c_i q_i for Q of shape (K, k, m, d), as one mixture (k, K m, d)."""
    K, k, m, d = Q.l.shape
    stack = lambda z: jnp.moveaxis(z, 0, 1).reshape(k, K * m, *z.shape[3:])  # noqa: E731
    return Q.replace(l=stack(Q.l), x=stack(Q.x), a=stack(c[:, None, None] * Q.a))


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
    import torch
    from ax import Client, RangeParameterConfig

    # Ax gives every module its own INFO logger, quiet them all
    for name in list(logging.root.manager.loggerDict):
        if name == "ax" or name.startswith("ax."):
            logging.getLogger(name).setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", module=r"(ax|botorch|gpytorch|linear_operator)\b.*")
    # one thread: torch's intra-op pool next to JAX's slowed each Ax step 100x on 4 cores
    torch.set_num_threads(1)
    torch.manual_seed(seed)

    K = X_init.shape[1]
    names = [f"x{p}" for p in range(K)]
    finite: list[float] = []

    def objective(params: dict) -> float:
        c = jnp.asarray([params[n] for n in names])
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


def numpy_seed(key: Key) -> int:
    return int(jr.randint(key, (), 0, 2**31 - 1))
