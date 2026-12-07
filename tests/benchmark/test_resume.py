"""Runs resume and extend: an oracle built from a saved run's state replays it without calling
the target or recomputing cached steps, and the method goes on as an uninterrupted run would."""

import pickle

import jax.random as jr
import numpy as np
import pytest

from benchmark import BudgetExhausted, Oracle
from benchmark.methods import METHODS
from tests.ridge import RIDGES

N_INIT, SHORT, LONG = 3, 5, 7


class Counting:
    """The ridge target, counting its evaluations."""

    def __init__(self):
        self.target = RIDGES["gramacylee_ridge"]()
        self.d, self.k, self.calls = self.target.d, self.target.k, 0

    def __call__(self, u):
        self.calls += 1
        return self.target(u)


def spend(name, budget, history=None):
    target = Counting()
    oracle = Oracle(target, budget, N_INIT, history)
    try:
        METHODS[name](jr.key(0), oracle)
    except BudgetExhausted:
        pass
    return oracle, target.calls


# Ax draws its own randomness, so a resumed kundu run only keeps the replayed prefix
EXACT = ["ours", "ours_l2", "fixed_ard", "vien", "shilton", "ffbo", "cmaes", "random_prior", "random_uniform", "random_gp"]


@pytest.mark.parametrize("name", EXACT + ["kundu_rand"])
def test_extended_run_matches_an_uninterrupted_one(name):
    short, _ = spend(name, SHORT)
    state = pickle.loads(pickle.dumps(short.state()))  # as saved by benchmark/run.py
    extended, calls = spend(name, LONG, state)
    assert calls == LONG - SHORT  # the replayed evaluations never reach the target
    assert extended.ys[:SHORT] == short.ys and len(extended.ys) == LONG
    assert extended.wall_times[:SHORT] == short.wall_times
    assert all(np.diff(extended.wall_times) >= 0)
    if name in EXACT:
        straight, _ = spend(name, LONG)
        np.testing.assert_allclose(extended.ys, straight.ys, rtol=1e-9)
        # per-step diagnostics are logged for replayed steps too
        for name, values in straight.diagnostics.items():
            np.testing.assert_allclose(np.stack(extended.diagnostics[name]), np.stack(values), rtol=1e-9)


def test_cached_steps_replay_in_order_then_compute():
    oracle = Oracle(Counting(), 4, 2, {"y": [1.0], "eval_time": [0.1], "wall_time": [0.2], "memo": {"s": [10, 11]}})
    assert [oracle.cached("s", lambda: 99) for _ in range(3)] == [10, 11, 99]
    assert oracle.replaying and oracle(None) == 1.0 and not oracle.replaying
    assert oracle.state()["memo"]["s"] == [10, 11, 99]
