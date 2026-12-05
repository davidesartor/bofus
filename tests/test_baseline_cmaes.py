import jax.random as jr
import numpy as np
import pytest

from evaluation import BudgetExhausted, Oracle, get_method, make_problem

pytest.importorskip("cma")


@pytest.mark.parametrize("method", ["cmaes", "cmaes_ipop"])
@pytest.mark.parametrize("target", ["gramacylee_ridge", "ackley_ridge"])
def test_cmaes_spends_the_budget(method, target):
    problem, target_fn = make_problem(target, budget=12, n_init=4)
    oracle = Oracle(problem, target_fn)
    with pytest.raises(BudgetExhausted):
        get_method(method)(jr.key(0), oracle, problem, m=4)
    assert oracle.n == problem.budget
    assert np.all(np.isfinite(oracle.ys))


def test_cmaes_is_deterministic():
    problem, target_fn = make_problem("gramacylee_ridge", budget=12, n_init=4)
    ys = []
    for _ in range(2):
        oracle = Oracle(problem, target_fn)
        with pytest.raises(BudgetExhausted):
            get_method("cmaes")(jr.key(3), oracle, problem, m=4)
        ys.append(oracle.ys)
    assert ys[0] == ys[1]
