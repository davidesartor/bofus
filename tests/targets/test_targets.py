import pytest
import torch

from alga.targets import TARGETS
from alga.targets.ridge import ackley, gramacy_lee, hartmann3, michalewicz, rosenbrock

SYNTHETIC = [name for name in TARGETS if name.endswith(("_ridge", "_projection"))]


@pytest.mark.parametrize(
    "profile, argmin",
    [
        (gramacy_lee, [(0.548563444 - 0.5) / 2]),
        (ackley, [0.5, 0.5]),
        (hartmann3, [0.114614, 0.555649, 0.852547]),
        (rosenbrock, [0.4] * 4),
    ],
)
def test_profiles_vanish_at_their_minimizer(profile, argmin):
    assert float(profile(torch.tensor(argmin, dtype=torch.float64))) == pytest.approx(
        0.0, abs=1e-4
    )


@pytest.mark.parametrize(
    "profile, d",
    [(gramacy_lee, 1), (ackley, 2), (hartmann3, 3), (rosenbrock, 4), (michalewicz, 5)],
)
def test_profiles_are_nonnegative(profile, d):
    u = torch.rand(
        256, d, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )
    assert min(float(profile(ui)) for ui in u) >= -1e-6


@pytest.mark.parametrize("name", SYNTHETIC)
def test_synthetic_targets_give_finite_nonnegative_values(name):
    target = TARGETS[name]()
    value = target(lambda x: torch.sin(3 * x.sum(-1, keepdim=True)))
    assert len(SYNTHETIC) == 10 and target.optimum == 0.0
    assert value >= 0.0 and value < float("inf")
