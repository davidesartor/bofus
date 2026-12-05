"""Our methods, registered with the evaluation harness."""

import jax.random as jr
from jaxtyping import Key

from evaluation import Oracle, Problem, register

from .ours import PROFILES, _OracleTarget, run as _run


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
    control = hasattr(oracle.target, "env_id")
    seed = int(jr.randint(key, (), 0, 2**31 - 1))
    _run(
        seed=seed,
        target_fn=_OracleTarget(oracle, problem, control),
        profile=PROFILES[profile],
        m=m,
        initial_acquisitions=problem.n_init,
        budget=problem.budget,
        batch_size=batch_size,
        fixed_l=fixed_l,
        distance=distance,
    )

from . import shared  # noqa: E402,F401  (registers "shared", the 2x2 cells)
