import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from benchmark import X_RANGE, BudgetExhausted, Oracle
from benchmark.methods import METHODS
from benchmark.targets import TARGETS
from bofus import rkhs


@pytest.fixture
def oracle():
    return Oracle(TARGETS["gramacylee_ridge"](), budget=5, n_init=3)


def test_oracle_describes_the_target_and_hides_the_optimum(oracle):
    assert (oracle.d, oracle.k, oracle.periodic, oracle.budget, oracle.n_init) == (1, 1, None, 5, 3)
    assert not hasattr(oracle, "optimum")


def test_oracle_enforces_budget_and_records(oracle):
    fs = rkhs.RBFMixture.sample(jr.key(0), (oracle.n_init, oracle.k, 4, oracle.d), X_RANGE)
    with pytest.raises(BudgetExhausted):
        for i in range(10):
            oracle(jax.tree.map(lambda z: z[i % oracle.n_init], fs))
    assert oracle.n == oracle.budget == len(oracle.eval_times) == len(oracle.candidates)
    assert oracle.remaining == 0
    assert oracle.best == min(oracle.ys)


@pytest.mark.parametrize("name", ["random_prior", "random_uniform"])
def test_random_search_spends_the_budget(oracle, name):
    with pytest.raises(BudgetExhausted):
        METHODS[name](jr.key(0), oracle)
    assert oracle.n == oracle.budget
    assert bool(jnp.all(jnp.isfinite(jnp.asarray(oracle.ys))))
    u = oracle.candidates[-1]
    assert u.l.shape == (1, 8, 1) and bool(jnp.all((u.l >= 1e-3 - 1e-12) & (u.l <= 1.0 + 1e-12)))


def test_ours_and_the_cells_spend_the_budget():
    for name in ("ours", "ours_uniform", "fixed_ard"):
        oracle = Oracle(TARGETS["gramacylee_ridge"](), budget=5, n_init=4)
        METHODS[name](jr.key(0), oracle, m=2)  # bofus.minimize stops at the budget itself
        assert oracle.n == oracle.budget
