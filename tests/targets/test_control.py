import gymnasium as gym
import numpy as np
import pytest
import torch

from alga.rkhs import Domain, RBFMixture
from alga.targets import TARGETS
from alga.targets.gymnasium import ENVS

CONTROL = [
    ("Pendulum-v1", 2, 1),
    ("Swimmer-v5", 8, 2),
    ("Ant-v5", 27, 8),
]


def random_function(d: int, k: int) -> RBFMixture:
    """A random candidate (k, 4, d) with squared lengthscales in [0.01, 1]."""
    generator = torch.Generator().manual_seed(0)
    shape = (1, k, 4, d)
    return RBFMixture.sample(shape, Domain(), (0.01, 1.0), (-3.0, 3.0), generator=generator)[0]


@pytest.mark.parametrize("env_id, d, k", CONTROL)
def test_control_tasks_are_finite_and_deterministic(env_id, d, k):
    t = ENVS[env_id](n_rollouts=2)
    assert (t.d, t.k, t.optimum) == (d, k, None)
    f = random_function(d, k)
    y = t(f)
    assert np.isfinite(y)
    assert float(y) == float(t(f))


@pytest.mark.parametrize("env_id, k", [("Pendulum-v1", 1), ("Swimmer-v5", 2), ("Ant-v5", 8)])
def test_open_loop_tasks_are_finite_and_deterministic(env_id, k):
    t = ENVS[env_id](n_rollouts=2, open_loop=True)
    assert (t.d, t.k, t.optimum) == (1, k, None)
    f = random_function(1, k)
    y = t(f)
    assert np.isfinite(y)
    assert float(y) == float(t(f))


def first_policy_input(t) -> np.ndarray:
    """Input f sees at the first step of the first rollout."""
    inputs = []

    def f(x):
        inputs.append(np.asarray(x))
        return np.zeros(t.k)

    t.n_rollouts = 1
    t(f)
    return inputs[0]


def test_bounded_observations_map_linearly_to_the_input_box():
    t = ENVS["Swimmer-v5"]()
    env = gym.make(t.env_id)
    obs, _ = env.reset(seed=0)
    expected = 2 * (obs[1:] - t.low[1:]) / (t.high[1:] - t.low[1:]) - 1
    np.testing.assert_allclose(first_policy_input(t)[1:], expected, rtol=1e-6)


@pytest.mark.parametrize(
    "env_id, inputs, angles",
    [
        ("Pendulum-v1", ("periodic", "box"), ((1, 0),)),
    ],
)
def test_angle_pairs_fold_into_periodic_inputs(env_id, inputs, angles):
    t = ENVS[env_id]()
    np.testing.assert_array_equal(t.periodic, np.array(inputs) == "periodic")
    env = gym.make(env_id)
    obs, _ = env.reset(seed=0)
    z = first_policy_input(t)
    assert z.shape == (len(inputs),)
    assert bool(((z >= -1.0) & (z <= 1.0)).all())
    for (s, c), i in zip(angles, np.flatnonzero(t.periodic)):
        angle = np.pi * z[i]
        np.testing.assert_allclose(
            [np.sin(angle), np.cos(angle)], [obs[s], obs[c]], atol=1e-5
        )


def test_registry_has_each_task_closed_and_open_loop():
    assert {f"{e}{s}" for e in ENVS for s in ("", "-open-loop")} <= set(TARGETS)
    assert all(TARGETS[f"{e}-open-loop"]().open_loop for e in ENVS)
