"""CMA-ES (pycma, Hansen) on the coefficients of the shared fixed RBF basis.

A non-model-based black-box reference: the search space is the k*m coefficients of
bofus.fixed_basis, boxed by A_RANGE. See README.md for every
setting and where it comes from. pycma is imported lazily so `import benchmark.methods` works
without it.
"""

import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Key

import bofus
from benchmark import X_RANGE, Oracle

A_RANGE = (-3.0, 3.0)  # coefficient box, as bofus.minimize's amplitudes

SIGMA0_FRACTION = 0.25  # pycma (fmin2 docstring): sigma0 about 1/4th of the domain width


def _setup(key: Key, oracle: Oracle, m: int):
    """The fixed basis, a sampler of uniform initial means, sigma0 and pycma options."""
    # identical across fixed-basis methods
    basis = bofus.fixed_basis(jr.fold_in(key, 0), oracle.d, oracle.k, m, X_RANGE, oracle.periodic)
    n = oracle.k * m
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


def _objective(oracle: Oracle, basis, m: int):
    def f(x) -> float:
        a = jnp.asarray(np.reshape(x, (oracle.k, m)))
        return oracle(basis.replace(a=a))  # raises BudgetExhausted when the budget is spent

    return f


def run(key: Key, oracle: Oracle, m: int = 16) -> None:
    """CMA-ES with pycma's default settings, ask/tell, until the oracle's budget is spent.

    There is no separate initial design (oracle.n_init is ignored): every candidate,
    the first generation included, counts toward the budget. A generation interrupted by
    BudgetExhausted is never told to CMA-ES. Should pycma's own termination criteria
    trigger before the budget is spent, CMA-ES is restarted from a fresh uniform initial
    mean with the same (default) settings, i.e. independent restarts without any
    population-size increase.
    """
    import cma

    basis, x0, sigma0, opts = _setup(key, oracle, m)
    f = _objective(oracle, basis, m)
    while True:
        es = cma.CMAEvolutionStrategy(x0(), sigma0, opts)
        while not es.stop():
            xs = es.ask()
            es.tell(xs, [f(x) for x in xs])
        opts = {**opts, "seed": opts["seed"] + 1}  # as pycma's own fmin does on restart


def run_ipop(key: Key, oracle: Oracle, m: int = 16, restarts: int = 9) -> None:
    """IPOP-CMA-ES via pycma's own cma.fmin2(restarts=..., incpopsize=2), each restart
    from a fresh uniform initial mean (x0 passed as a callable, as pycma recommends).
    Same basis, sigma0, bounds and seeding as "cmaes".
    """
    import cma

    basis, x0, sigma0, opts = _setup(key, oracle, m)
    f = _objective(oracle, basis, m)
    cma.fmin2(f, x0, sigma0, options=opts, restarts=restarts, incpopsize=2, bipop=False)
