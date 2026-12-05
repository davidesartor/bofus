"""CMA-ES (pycma, Hansen) on the coefficients of the shared fixed RBF basis.

A non-model-based black-box reference: the search space is the k*m coefficients of
benchmark.fixed_basis, boxed by benchmark.design.A_RANGE. See README.md for every
setting and where it comes from. pycma is imported lazily so `import benchmark.methods` works
without it.
"""

import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Key

from benchmark import Oracle, Problem, fixed_basis, register
from benchmark.design import A_RANGE

SIGMA0_FRACTION = 0.25  # pycma (fmin2 docstring): sigma0 about 1/4th of the domain width


def _setup(key: Key, problem: Problem, m: int):
    """The fixed basis, a sampler of uniform initial means, sigma0 and pycma options."""
    basis = fixed_basis(jr.fold_in(key, 0), problem, m)  # identical across fixed-basis methods
    n = problem.k * m
    lo, hi = A_RANGE
    key_seed, key_x0 = jr.split(jr.fold_in(key, 1))
    seed = int(jr.randint(key_seed, (), 1, 2**31 - 1))  # pycma treats 0/None as "time"
    rng = np.random.default_rng(np.asarray(jr.key_data(key_x0)))

    def x0() -> np.ndarray:
        return rng.uniform(lo, hi, n)

    sigma0 = SIGMA0_FRACTION * (hi - lo)
    opts = {
        "bounds": [lo, hi],  # default BoundaryHandler: BoundTransform
        "seed": seed,
        # silence pycma (no console output, no outcmaes/ log files); not algorithmic
        "verbose": -9,
        "verb_disp": 0,
        "verb_log": 0,
    }
    return basis, x0, sigma0, opts


def _objective(oracle: Oracle, basis, problem: Problem, m: int):
    def f(x) -> float:
        a = jnp.asarray(np.reshape(x, (problem.k, m)))
        return oracle(basis.mixture(a))  # raises BudgetExhausted when the budget is spent

    return f


@register("cmaes")
def run(key: Key, oracle: Oracle, problem: Problem, m: int = 16) -> None:
    """CMA-ES with pycma's default settings, ask/tell, until the oracle's budget is spent.

    There is no separate initial design (problem.n_init is ignored): every candidate,
    the first generation included, counts toward the budget. A generation interrupted by
    BudgetExhausted is never told to CMA-ES. Should pycma's own termination criteria
    trigger before the budget is spent, CMA-ES is restarted from a fresh uniform initial
    mean with the same (default) settings, i.e. independent restarts without any
    population-size increase.
    """
    import cma

    basis, x0, sigma0, opts = _setup(key, problem, m)
    f = _objective(oracle, basis, problem, m)
    while True:
        es = cma.CMAEvolutionStrategy(x0(), sigma0, opts)
        while not es.stop():
            xs = es.ask()
            es.tell(xs, [f(x) for x in xs])
        opts = {**opts, "seed": opts["seed"] + 1}  # as pycma's own fmin does on restart


@register("cmaes_ipop")
def run_ipop(
    key: Key, oracle: Oracle, problem: Problem, m: int = 16, restarts: int = 9
) -> None:
    """IPOP-CMA-ES via pycma's own cma.fmin2(restarts=..., incpopsize=2), each restart
    from a fresh uniform initial mean (x0 passed as a callable, as pycma recommends).
    Same basis, sigma0, bounds and seeding as "cmaes".
    """
    import cma

    basis, x0, sigma0, opts = _setup(key, problem, m)
    f = _objective(oracle, basis, problem, m)
    cma.fmin2(f, x0, sigma0, options=opts, restarts=restarts, incpopsize=2, bipop=False)
