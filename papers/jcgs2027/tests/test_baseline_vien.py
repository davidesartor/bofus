import numpy as np
import pytest
import torch

from alga.targets import TARGETS

from benchmark import BudgetExhausted, Oracle
from benchmark.methods import METHODS

# a short search keeps the test fast, the defaults are exercised by benchmark/run.py
FAST = dict(steps=20, restarts=4, gp_restarts=2)


@pytest.mark.parametrize(
    "target, acquisition",
    [("gramacylee_ridge", "ei"), ("ackley_ridge", "ei"), ("gramacylee_ridge", "ucb")],
)
def test_vien_spends_the_budget(target, acquisition):
    oracle = Oracle(TARGETS[target](), budget=12, n_init=4)
    with pytest.raises(BudgetExhausted):
        METHODS["vien"](0, oracle, acquisition=acquisition, **FAST)
    assert oracle.n == oracle.budget
    assert np.all(np.isfinite(oracle.ys))
    # candidates are m-atom expansions in the RKHS of one fixed bandwidth
    u = oracle.candidates[-1]
    assert u.x.shape == u.l.shape == (oracle.k, 16, oracle.d)
    assert torch.allclose(u.l, u.l.flatten()[0])


def test_kmp_recovers_a_sparse_function():
    from benchmark.methods.baselines.vien import _k, _kmp

    generator = torch.Generator().manual_seed(1)
    Z = 2 * torch.rand(20, 2, generator=generator) - 1
    w = torch.zeros(20)
    w[[3, 11]] = torch.tensor([1.5, -0.7])
    l1 = torch.tensor([0.1, 0.1])
    centres, beta = _kmp(Z, w, l1, m=2)
    # the reconstruction matches h in the RKHS norm
    G = _k(Z, Z, l1)
    S = _k(Z, centres, l1)
    err = w @ G @ w - 2 * w @ S @ beta + beta @ _k(centres, centres, l1) @ beta
    assert err < 1e-8
