import pytest
import torch

from alga import utils


def test_sobol_stratifies_every_coordinate():
    """With n a power of 2, each flattened coordinate places exactly one sample in each of n strata."""
    n, shape = 16, (16, 2, 3)
    u = utils.sobol_sample(shape, torch.Generator().manual_seed(2))
    assert u.shape == shape
    assert bool((u >= 0.0).all())
    assert bool((u < 1.0).all())
    strata = torch.sort(torch.floor(u.reshape(n, -1) * n), dim=0).values
    assert bool((strata == torch.arange(n)[:, None]).all())


def test_sobol_is_seeded_by_the_generator():
    draw = lambda seed: utils.sobol_sample(
        (8, 3), torch.Generator().manual_seed(seed)
    )  # noqa: E731
    assert torch.equal(draw(1), draw(1))
    assert not torch.equal(draw(1), draw(2))


def test_rescale_maps_unit_interval_to_box():
    low, high = torch.tensor([-1.0, 0.0]), torch.tensor([1.0, 10.0])
    assert utils.rescale(torch.zeros(2), low, high).tolist() == pytest.approx(
        low.tolist()
    )
    assert utils.rescale(torch.ones(2), low, high).tolist() == pytest.approx(
        high.tolist()
    )
    assert utils.rescale(torch.full((2,), 0.5), low, high).tolist() == pytest.approx(
        ((low + high) / 2).tolist()
    )


def test_safe_sqrt_has_zero_gradient_at_and_below_zero():
    x = torch.tensor([-1.0, 0.0, 4.0], requires_grad=True)
    utils.safe_sqrt(x).sum().backward()
    assert x.grad.tolist() == [0.0, 0.0, 0.25]
