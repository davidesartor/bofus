"""Runs resume: ours and the BO baselines retell a saved run and go on as an uninterrupted run
would, without calling the target again; cmaes and random search start over."""

import json

import numpy as np
import pytest
from alga import rkhs
from alga.targets import TARGETS

from benchmark import BudgetExhausted, Oracle
from benchmark.methods import METHODS
from benchmark.run import load_history

N_INIT, SHORT, LONG = 3, 5, 7


class Counting:
    """The ridge target, counting its evaluations."""

    def __init__(self):
        self.target = TARGETS["gramacylee_ridge"]()
        self.d, self.k, self.calls = self.target.d, self.target.k, 0

    def __call__(self, u):
        self.calls += 1
        return self.target(u)


def spend(name, budget, history=None, **settings):
    target = Counting()
    oracle = Oracle(target, budget, N_INIT, history)
    try:
        METHODS[name](0, oracle, **(settings or dict(m=2)))
    except BudgetExhausted:
        pass
    return oracle, target.calls


def saved(oracle: Oracle, path) -> dict:
    """The oracle's run saved as benchmark/run.py saves it, and loaded back."""
    candidates = {}
    if all(isinstance(u, rkhs.RBFMixture) for u in oracle.candidates):
        candidates = {f"candidate_{v}": np.stack([getattr(u, v).numpy() for u in oracle.candidates]) for v in "lxa"}
    np.savez(
        path,
        y=np.asarray(oracle.ys),
        eval_time=np.asarray(oracle.eval_times),
        wall_time=np.asarray(oracle.wall_times),
        segments=json.dumps(oracle.segments),
        **candidates,
        **{f"step_{k}": np.stack(v) for k, v in oracle.diagnostics.items()},
    )
    return load_history(np.load(path), oracle.domain)


@pytest.mark.parametrize("name", ["ours", "ours_rkhs", "botorch", "ours_no_prune"])
def test_ours_resumes_by_retelling(name, tmp_path):
    short, _ = spend(name, SHORT)
    extended, calls = spend(name, LONG, saved(short, tmp_path / "run.npz"))
    assert calls == LONG - SHORT  # the resumed evaluations never reach the target
    assert extended.ys[:SHORT] == short.ys and len(extended.ys) == LONG
    assert extended.wall_times[:SHORT] == short.wall_times
    assert all(np.diff(extended.wall_times) >= 0)
    assert [s["first"] for s in extended.segments] == [0, SHORT]
    straight, _ = spend(name, LONG)
    np.testing.assert_allclose(extended.ys, straight.ys, rtol=1e-6)
    for key, values in straight.diagnostics.items():
        assert len(extended.diagnostics[key]) == len(values) == LONG - N_INIT


BASELINES = dict(
    vien=dict(m=2, restarts=2, steps=10),
    shilton=dict(n_points=64),
    ffbo=dict(m=2, n_quad=64),
    kundu_rand=dict(m=2, n_pool=200),
)


@pytest.mark.parametrize("name", BASELINES)
def test_baselines_resume_by_retelling(name, tmp_path):
    settings = BASELINES[name]
    short, _ = spend(name, SHORT, **settings)
    extended, calls = spend(name, LONG, saved(short, tmp_path / "run.npz"), **settings)
    assert calls == LONG - SHORT  # the resumed evaluations never reach the target
    assert extended.ys[:SHORT] == short.ys and len(extended.ys) == LONG
    assert [s["first"] for s in extended.segments] == [0, SHORT]
    if name != "kundu_rand":  # Ax's own random state does not resume
        straight, _ = spend(name, LONG, **settings)
        np.testing.assert_allclose(extended.ys, straight.ys, rtol=1e-6)


def test_other_methods_start_over(tmp_path):
    short, _ = spend("random_prior", SHORT)
    extended, calls = spend("random_prior", LONG, saved(short, tmp_path / "run.npz"))
    assert calls == LONG and extended.ys[:SHORT] == short.ys
    assert [s["first"] for s in extended.segments] == [0]
