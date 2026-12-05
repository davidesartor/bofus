import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from evaluation import (
    BudgetExhausted,
    Oracle,
    fixed_basis,
    get_method,
    initial_design,
    make_problem,
)


@pytest.fixture
def ridge():
    return make_problem("gramacylee_ridge", budget=5, n_init=3)


def test_oracle_enforces_budget_and_records(ridge):
    problem, target = ridge
    oracle = Oracle(problem, target)
    fs = initial_design(jr.key(0), problem, m=4)
    with pytest.raises(BudgetExhausted):
        for i in range(10):
            oracle(jax.tree.map(lambda z: z[i % problem.n_init], fs))
    assert oracle.n == problem.budget == len(oracle.eval_times) == len(oracle.candidates)
    assert oracle.best == min(oracle.ys)


def test_fixed_basis_shapes_and_shared_lengthscale(ridge):
    problem, target = ridge
    basis = fixed_basis(jr.key(0), problem, m=6)
    assert basis.x.shape == basis.l.shape == (problem.k, 6, problem.d)
    assert jnp.allclose(basis.l, basis.l.ravel()[0])
    lo, hi = problem.x_range
    assert jnp.all((basis.x >= lo) & (basis.x <= hi))
    y = Oracle(problem, target)(basis.mixture(jnp.zeros((problem.k, 6))))
    assert jnp.isfinite(y)


def test_random_prior_spends_the_budget(ridge):
    problem, target = ridge
    oracle = Oracle(problem, target)
    with pytest.raises(BudgetExhausted):
        get_method("random_prior")(jr.key(0), oracle, problem)
    assert oracle.n == problem.budget
