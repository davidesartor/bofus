"""Every method's first evaluation is the zero function."""

import pytest
import torch

from alga.targets import TARGETS

from benchmark import BudgetExhausted, Oracle
from benchmark.methods import METHODS

SETTINGS = dict(kundu_rand=dict(n_pool=200), shilton=dict(n_points=64))
NAMES = ["ours", "botorch", "vien", "shilton", "kundu_rand", "ffbo", "cmaes", "random_prior", "random_uniform", "random_gp"]


@pytest.mark.parametrize("target", ["gramacylee_ridge", "ackley_projection"])
@pytest.mark.parametrize("name", NAMES)
def test_first_evaluation_is_the_zero_function(name, target):
    oracle = Oracle(TARGETS[target](), budget=3, n_init=3)
    try:
        METHODS[name](0, oracle, **SETTINGS.get(name, {}))
    except BudgetExhausted:
        pass
    x = 2 * torch.rand(20, oracle.d) - 1
    values = [u(x) for u in oracle.candidates]
    assert values[0].abs().max() < 1e-12  # pycma rounds the injected point
    assert all(v.abs().max() > 1e-6 for v in values[1:])
