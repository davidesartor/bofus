import jax.random as jr
import numpy as np
import pytest

from evaluation import BudgetExhausted, Oracle, get_method, make_problem


@pytest.mark.parametrize("target", ["gramacylee_ridge", "ackley_ridge"])
def test_shilton_spends_budget(target):
    problem, fn = make_problem(target, budget=12, n_init=4)
    oracle = Oracle(problem, fn)
    # a short inner loop so the outer loop resamples the subspace twice within the budget
    with pytest.raises(BudgetExhausted):
        get_method("shilton")(jr.key(0), oracle, problem, inner_budget=3)
    assert oracle.n == problem.budget
    assert np.all(np.isfinite(oracle.ys))
