"""Our method and the 2x2 cells: bofus.minimize on the oracle."""

import jax.random as jr
from jaxtyping import Key

import bofus
from benchmark import X_RANGE, Oracle


def run(
    key: Key,
    oracle: Oracle,
    representation: str = "free",
    geometry: str = "rkhs",
    m: int | None = None,
    fixed_l: float | None = None,
    sampler: str = "prior",
) -> None:
    """Free atoms in the ambient RKHS by default; the 2x2 cells change representation and
    geometry, fixed_l gives the NeurIPS method, sampler="uniform" draws free atoms uniformly
    in the parameter box instead of from the function-space prior."""
    bofus.minimize(
        lambda u, **kw: oracle(u),
        oracle.d,
        oracle.k,
        oracle.budget,
        n_init=oracle.n_init,
        m=m,
        x_range=X_RANGE,
        periodic=oracle.periodic,
        representation=representation,
        geometry=geometry,
        fixed_l=fixed_l,
        sampler=sampler,
        include_zero=hasattr(oracle._target, "env_id"),  # control: start from the idle action
        seed=int(jr.randint(key, (), 0, 2**31 - 1)),
    )
