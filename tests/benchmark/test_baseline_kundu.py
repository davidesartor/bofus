import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

pytest.importorskip("ax")  # Ax runs the BO on the cube, as in the paper

from benchmark.methods.kundu import subspace
from benchmark import BudgetExhausted, Oracle
from benchmark.methods import METHODS
from tests.ridge import RIDGES

# small runs
CASES = {
    "kundu_rand": dict(budget=12, hparams=dict(R=2, n_pool=200)),
}


@pytest.mark.parametrize("target", ["gramacylee_ridge", "ackley_ridge"])
@pytest.mark.parametrize("method", list(CASES))
def test_spends_the_budget(method, target):
    case = CASES[method]
    oracle = Oracle(RIDGES[target](), budget=case["budget"], n_init=4)
    with pytest.raises(BudgetExhausted):
        METHODS[method](jr.key(0), oracle, **case["hparams"])
    assert oracle.n == oracle.budget
    assert np.all(np.isfinite(oracle.ys))


def test_projection_is_consistent():
    oracle = Oracle(RIDGES["ackley_ridge"](), budget=1, n_init=1)
    pool = subspace.sample_rho(jr.key(0), oracle, 6, 4)
    Q = subspace.take(pool, jnp.arange(3))
    # projecting the basis onto itself gives the identity
    assert np.allclose(subspace.coordinates(Q, Q), np.eye(3), atol=1e-8)

