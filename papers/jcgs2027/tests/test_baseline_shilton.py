import numpy as np
import pytest

from alga.targets import TARGETS

from benchmark import BudgetExhausted, Oracle
from benchmark.methods import METHODS


@pytest.mark.parametrize("target", ["gramacylee_ridge", "ackley_ridge"])
def test_shilton_spends_budget(target):
    oracle = Oracle(TARGETS[target](), budget=12, n_init=4)
    # a short inner loop so the outer loop resamples the subspace twice within the budget
    with pytest.raises(BudgetExhausted):
        METHODS["shilton"](0, oracle, inner_budget=3)
    assert oracle.n == oracle.budget
    assert np.all(np.isfinite(oracle.ys))
