import jax.random as jr
import numpy as np
import pytest

from benchmark import BudgetExhausted, Oracle
from benchmark.methods import METHODS
from benchmark.targets import TARGETS


@pytest.mark.parametrize("target", ["gramacylee_ridge", "ackley_ridge"])
def test_shilton_spends_budget(target):
    oracle = Oracle(TARGETS[target](), budget=12, n_init=4)
    # a short inner loop so the outer loop resamples the subspace twice within the budget
    with pytest.raises(BudgetExhausted):
        METHODS["shilton"](jr.key(0), oracle, inner_budget=3)
    assert oracle.n == oracle.budget
    assert np.all(np.isfinite(oracle.ys))
