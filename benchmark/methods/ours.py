"""Our method, its ablations and the 2x2 cells: alga.minimize on the oracle."""

import jax.random as jr
from jaxtyping import Key

import alga
from benchmark import X_RANGE, Oracle


def run(
    key: Key,
    oracle: Oracle,
    representation: str = "free",
    geometry: str = "rkhs",
    m: int | None = None,
    fixed_l: float | str | None = None,
    sampler: str = "prior",
    init_sampler: str | None = None,
    sigma0: float = 1.0,
    coverage: float = 1.0,
    use_periodic: bool = True,
    include_zero: bool = True,
) -> None:
    """Free atoms in the ambient RKHS by default. The 2x2 cells change representation and
    geometry; fixed_l="prior" shares the prior's median lengthscale (the NeurIPS method);
    sampler="uniform" draws free atoms uniformly in the parameter box instead of from the
    function-space prior (init_sampler for the initial design alone); sigma0 and coverage
    are the prior's two knobs; use_periodic=False treats wrapping inputs as bounded;
    include_zero=False drops the zero function (the idle action) from the initial design of
    control targets."""
    alga.minimize(
        oracle,
        oracle.d,
        oracle.k,
        oracle.budget,
        n_init=oracle.n_init,
        m=m,
        x_range=X_RANGE,
        periodic=oracle.periodic if use_periodic else None,
        representation=representation,
        geometry=geometry,
        fixed_l=fixed_l,
        sampler=sampler,
        init_sampler=init_sampler,
        sigma0=sigma0,
        coverage=coverage,
        include_zero=include_zero and hasattr(oracle._target, "env_id"),  # control: idle action first
        seed=int(jr.randint(key, (), 0, 2**31 - 1)),
        memo=lambda compute: log_step(oracle, oracle.cached("step", compute)),  # resumed runs replay
    )


def log_step(oracle: Oracle, step):
    """Log a suggestion's diagnostics (alga.acquisition.Step) and pass it on."""
    z, info = step
    oracle.log(
        log_ei=info.log_ei,
        restarts_moved=info.moved,
        iterations=info.iterations,
        gp_lengthscale=info.hyper.ls,
        gp_mean=info.hyper.mean,
        gp_noise=info.hyper.noise,
    )
    return step
