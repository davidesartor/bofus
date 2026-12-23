"""CMA-ES (pycma, Hansen) on the coefficients of the shared fixed RBF basis.

A non-model-based black-box reference: the search space is the k*m coefficients of
alga.spaces.fixed_basis, boxed as alga.spaces.AmplitudeSpace boxes them. Every setting and where it
comes from is in the paper appendix. pycma is imported lazily so `import benchmark.methods` works
without it.
"""

import numpy as np
import torch

import alga
from benchmark import Oracle, Timer

SIGMA0_FRACTION = 0.25  # pycma (fmin2 docstring): sigma0 about 1/4th of the domain width


def _setup(seed: int, oracle: Oracle, m: int):
    """The fixed basis, a sampler of uniform initial means, sigma0 and pycma options."""
    # identical across fixed-basis methods
    basis = alga.spaces.fixed_basis(seed, oracle.d, oracle.k, m, oracle.domain)
    n = oracle.k * m
    lo, hi = alga.spaces.AmplitudeSpace(basis).a_bounds
    seed_cma, seed_x0 = np.random.SeedSequence([seed, 1]).spawn(2)
    cma_seed = 1 + int(seed_cma.generate_state(1)[0]) % (2**31 - 2)  # pycma treats 0/None as "time"
    rng = np.random.default_rng(seed_x0)

    def x0() -> np.ndarray:
        return rng.uniform(lo, hi, n)

    sigma0 = SIGMA0_FRACTION * (hi - lo)
    opts = {
        "bounds": [lo, hi],  # default BoundaryHandler: BoundTransform
        "seed": cma_seed,
        # silence pycma (no console output, no outcmaes/ log files); not algorithmic
        "verbose": -9,
        "verb_disp": 0,
        "verb_log": 0,
    }
    return basis, x0, sigma0, opts


def _objective(oracle: Oracle, basis, m: int):
    def f(x, **diagnostics) -> float:
        a = torch.as_tensor(np.reshape(x, (oracle.k, m)))
        return oracle(basis.replace(a=a), **diagnostics)  # raises BudgetExhausted when the budget is spent

    return f


def run(seed: int, oracle: Oracle, m: int = 16) -> None:
    """CMA-ES with pycma's default settings, ask/tell, until the oracle's budget is spent.

    There is no separate initial design (oracle.n_init is ignored): every candidate,
    the first generation included, counts toward the budget. The first one is the zero
    function, injected as in every method's design. A generation interrupted by
    BudgetExhausted is never told to CMA-ES. Should pycma's own termination criteria
    trigger before the budget is spent, CMA-ES is restarted from a fresh uniform initial
    mean with the same (default) settings, i.e. independent restarts without any
    population-size increase.
    """
    import cma

    basis, x0, sigma0, opts = _setup(seed, oracle, m)
    f = _objective(oracle, basis, m)
    timer = Timer()
    injected = [np.zeros(oracle.k * m)]
    while True:
        es = cma.CMAEvolutionStrategy(x0(), sigma0, opts)
        es.inject(injected, force=True)
        injected = []
        while not es.stop():
            with timer("acquisition"):
                xs = es.ask()
            # no model: ask (and the previous tell) shared by the generation
            seconds = {name: t / len(xs) for name, t in timer.pop().items()}
            ys = [f(x, **seconds) for x in xs]
            with timer("acquisition"):
                es.tell(xs, ys)
        opts = {**opts, "seed": opts["seed"] + 1}  # as pycma's own fmin does on restart

