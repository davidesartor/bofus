import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from benchmark import BudgetExhausted, Oracle
from benchmark.methods import METHODS
from benchmark.targets import TARGETS

# a short search keeps the test fast, the defaults are exercised by benchmark/run.py
FAST = dict(steps=20, restarts=4, gp_restarts=2)


@pytest.mark.parametrize(
    "target, acquisition",
    [("gramacylee_ridge", "ei"), ("ackley_ridge", "ei"), ("gramacylee_ridge", "ucb")],
)
def test_vien_spends_the_budget(target, acquisition):
    oracle = Oracle(TARGETS[target](), budget=12, n_init=4)
    with pytest.raises(BudgetExhausted):
        METHODS["vien"](jr.key(0), oracle, acquisition=acquisition, **FAST)
    assert oracle.n == oracle.budget
    assert np.all(np.isfinite(oracle.ys))
    # candidates are m-atom expansions in the RKHS of one fixed bandwidth
    u = oracle.candidates[-1]
    assert u.x.shape == u.l.shape == (oracle.k, 8, oracle.d)
    assert np.allclose(u.l, u.l.ravel()[0])


def test_kmp_recovers_a_sparse_function():
    from benchmark.methods.vien import _k, _kmp

    key_z, key_w = jr.split(jr.key(1))
    Z = jr.uniform(key_z, (20, 2), minval=-1, maxval=1)
    w = jnp.zeros(20).at[jnp.array([3, 11])].set(jnp.array([1.5, -0.7]))
    l1 = jnp.array([0.1, 0.1])
    centres, beta = _kmp(Z, w, jnp.ones(20, bool), l1, m=2)
    # the reconstruction matches h in the RKHS norm
    G = _k(Z, Z, l1)
    S = _k(Z, centres, l1)
    err = w @ G @ w - 2 * w @ S @ beta + beta @ _k(centres, centres, l1) @ beta
    assert err < 1e-8
