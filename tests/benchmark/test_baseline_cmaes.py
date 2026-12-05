import jax.random as jr
import numpy as np
import pytest

from benchmark import BudgetExhausted, Oracle
from benchmark.methods import METHODS
from benchmark.targets import TARGETS

pytest.importorskip("cma")


@pytest.mark.parametrize("method", ["cmaes", "cmaes_ipop"])
@pytest.mark.parametrize("target", ["gramacylee_ridge", "ackley_ridge"])
def test_cmaes_spends_the_budget(method, target):
    oracle = Oracle(TARGETS[target](), budget=12, n_init=4)
    with pytest.raises(BudgetExhausted):
        METHODS[method](jr.key(0), oracle, m=4)
    assert oracle.n == oracle.budget
    assert np.all(np.isfinite(oracle.ys))


def test_cmaes_is_deterministic():
    target = TARGETS["gramacylee_ridge"]()
    ys = []
    for _ in range(2):
        oracle = Oracle(target, budget=12, n_init=4)
        with pytest.raises(BudgetExhausted):
            METHODS["cmaes"](jr.key(3), oracle, m=4)
        ys.append(oracle.ys)
    assert ys[0] == ys[1]
