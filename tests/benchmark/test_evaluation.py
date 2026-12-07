import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

from benchmark import X_RANGE, BudgetExhausted, Oracle
from benchmark.methods import METHODS
from tests.ridge import RIDGES
from alga import rkhs


@pytest.fixture
def oracle():
    return Oracle(RIDGES["gramacylee_ridge"](), budget=5, n_init=3)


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


def test_random_gp_paths_are_smooth_unit_variance_and_wrap():
    from benchmark.methods.random_gp import sample_path

    x = jnp.linspace(-1, 1, 201)[:, None]
    ys = jnp.stack([jax.vmap(sample_path(jr.key(i), 1, 2, (True,), 0.5))(x) for i in range(200)])
    assert ys.shape == (200, 201, 2)
    assert float(jnp.var(ys)) == pytest.approx(1.0, rel=0.15)
    assert bool(jnp.allclose(ys[:, 0], ys[:, -1], atol=1e-5))  # period 2


def test_random_gp_spends_the_budget(oracle):
    with pytest.raises(BudgetExhausted):
        METHODS["random_gp"](jr.key(0), oracle)
    assert oracle.n == oracle.budget and bool(jnp.all(jnp.isfinite(jnp.asarray(oracle.ys))))


def test_ours_and_the_cells_spend_the_budget():
    for name in [n for n in METHODS if n.startswith(("ours", "fixed_", "free_"))]:
        oracle = Oracle(RIDGES["gramacylee_ridge"](), budget=5, n_init=4)
        METHODS[name](jr.key(0), oracle, m=2)  # alga.minimize stops at the budget itself
        assert oracle.n == oracle.budget


def test_zero_function_starts_ours_on_control_targets_only_with_include_zero():
    from benchmark.targets import TARGETS

    firsts = {}
    for name in ("ours", "ours_no_zero"):
        oracle = Oracle(TARGETS["Pendulum-v1-open-loop"](), budget=2, n_init=2)
        METHODS[name](jr.key(0), oracle, m=2)
        firsts[name] = oracle.candidates[0].a
    assert bool(jnp.all(firsts["ours"] == 0.0)) and not bool(jnp.all(firsts["ours_no_zero"] == 0.0))
