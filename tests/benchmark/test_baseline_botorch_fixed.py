import jax.random as jr
import numpy as np
import pytest

from benchmark import BudgetExhausted, Oracle
from benchmark.methods import METHODS
from benchmark.targets import TARGETS

pytest.importorskip("botorch")


@pytest.mark.parametrize("target", ["gramacylee_ridge", "ackley_ridge"])
def test_botorch_fixed_spends_the_budget(target):
    oracle = Oracle(TARGETS[target](), budget=12, n_init=4)
    with pytest.raises(BudgetExhausted):
        METHODS["botorch_fixed"](jr.key(0), oracle, m=4)
    assert oracle.n == oracle.budget
    assert np.all(np.isfinite(oracle.ys))
    a = oracle.candidates[-1].a  # coefficients stay in the box
    assert a.shape == (oracle.k, 4) and np.all(np.abs(a) <= 3.0 + 1e-9)
