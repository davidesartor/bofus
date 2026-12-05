"""Our method and the 2x2 cells in the evaluation harness: bofus.minimize."""

import jax.random as jr
from jaxtyping import Key

import bofus
from benchmark import Oracle, Problem, register


@register("ours")
def ours(
    key: Key,
    oracle: Oracle,
    problem: Problem,
    representation: str = "free",
    geometry: str = "rkhs",
    m: int | None = None,
    fixed_l: float | None = None,
) -> None:
    """Free atoms in the ambient RKHS by default; the 2x2 cells change representation and
    geometry, fixed_l gives the NeurIPS method."""
    bofus.minimize(
        lambda u, **kw: oracle(u),
        problem.d,
        problem.k,
        problem.budget,
        n_init=problem.n_init,
        m=m,
        x_range=problem.x_range,
        periodic=problem.periodic,
        representation=representation,
        geometry=geometry,
        fixed_l=fixed_l,
        include_zero=hasattr(oracle.target, "env_id"),  # control: start from the idle action
        seed=int(jr.randint(key, (), 0, 2**31 - 1)),
    )
