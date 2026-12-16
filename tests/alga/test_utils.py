import pytest
import torch

from alga import utils


def test_lhs_stratifies_every_coordinate():
    """Each flattened coordinate must place exactly one sample in each of the n strata."""
    n, dim = 32, 4
    u = utils.latin_hypercube_sample((n, dim), torch.Generator().manual_seed(1))
    assert u.shape == (n, dim)
    strata = torch.sort(torch.floor(u * n), dim=0).values
    assert bool((strata == torch.arange(n)[:, None]).all())


def test_lhs_stratifies_trailing_dims_jointly():
    """Stratification applies over the flattened trailing dims, whatever their shape."""
    n, shape = 16, (16, 2, 3)
    u = utils.latin_hypercube_sample(shape, torch.Generator().manual_seed(2))
    assert u.shape == shape
    strata = torch.sort(torch.floor(u.reshape(n, -1) * n), dim=0).values
    assert bool((strata == torch.arange(n)[:, None]).all())


def test_rescale_maps_unit_interval_to_box():
    low, high = torch.tensor([-1.0, 0.0]), torch.tensor([1.0, 10.0])
    assert utils.rescale(torch.zeros(2), low, high).tolist() == pytest.approx(low.tolist())
    assert utils.rescale(torch.ones(2), low, high).tolist() == pytest.approx(high.tolist())
    assert utils.rescale(torch.full((2,), 0.5), low, high).tolist() == pytest.approx(((low + high) / 2).tolist())


def test_safe_sqrt_has_zero_gradient_at_and_below_zero():
    x = torch.tensor([-1.0, 0.0, 4.0], requires_grad=True)
    utils.safe_sqrt(x).sum().backward()
    assert x.grad.tolist() == [0.0, 0.0, 0.25]
