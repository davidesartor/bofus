import jax.random as jr
import numpy as np
import pytest

from evaluation import BudgetExhausted, Oracle, get_method, make_problem

pytest.importorskip("botorch")


@pytest.mark.parametrize("target", ["gramacylee_ridge", "ackley_ridge"])
def test_botorch_fixed_spends_the_budget(target):
    problem, target_fn = make_problem(target, budget=12, n_init=4)
    oracle = Oracle(problem, target_fn)
    with pytest.raises(BudgetExhausted):
        get_method("botorch_fixed")(jr.key(0), oracle, problem, m=4)
    assert oracle.n == problem.budget
    assert np.all(np.isfinite(oracle.ys))
    a = oracle.candidates[-1].a  # coefficients stay in the box
    assert a.shape == (problem.k, 4) and np.all(np.abs(a) <= 3.0 + 1e-9)
