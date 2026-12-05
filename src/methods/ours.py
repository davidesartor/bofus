"""Our method in the evaluation harness: a thin adapter around bofus.minimize."""

import jax.random as jr
from jaxtyping import Key

import bofus
from bofus import kernels
from evaluation import Oracle, Problem, register

PROFILES = dict(
    rbf=kernels.rbf,
    matern12=kernels.matern12,
    matern32=kernels.matern32,
    matern52=kernels.matern52,
)


@register("ours")
def ours(
    key: Key,
    oracle: Oracle,
    problem: Problem,
    m: int = 8,
    profile: str = "matern52",
    distance: str = "rkhs",
    fixed_l: float | None = None,
    batch_size: int = 1,
) -> None:
    """Per-atom lengthscales, ambient-RKHS (or L2) geometry; fixed_l gives the NeurIPS method."""
    bofus.minimize(
        lambda u, **kw: oracle(u),
        problem.d,
        problem.k,
        problem.budget,
        n_init=problem.n_init,
        m=m,
        x_range=problem.x_range,
        periodic=problem.periodic,
        profile=PROFILES[profile],
        distance=distance,
        fixed_l=fixed_l,
        batch_size=batch_size,
        include_zero=hasattr(oracle.target, "env_id"),  # control: start from the idle action
        seed=int(jr.randint(key, (), 0, 2**31 - 1)),
    )
