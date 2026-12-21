import math

import pytest
import torch

from alga import rkhs, sampling

CIRCLE = rkhs.Domain(-1.0, 1.0, periodic=(True,))
INTERVAL = rkhs.Domain(-1.0, 1.0)


def draw(domain, n=4000, m=32, d=1, seed=0, **kwargs):
    generator = torch.Generator().manual_seed(seed)
    return sampling.sample_functions((n, m, d), domain, generator=generator, **kwargs)


def wrapped_correlation(
    r: torch.Tensor, l: torch.Tensor, width: float = 2.0
) -> torch.Tensor:
    """Correlation of wrapped atoms of squared width l at offsets r, one row per draw."""
    images = torch.arange(-4.0, 5.0) * width
    shifted = (r[None, :, None] + images) ** 2 / (4 * l[:, None, None])
    at_zero = images**2 / (4 * l[:, None])
    return torch.exp(-shifted).sum(-1) / torch.exp(-at_zero).sum(-1, keepdim=True)


@pytest.mark.parametrize("kappa", [1.0, 4.0])
def test_circle_covariance_matches_the_mixed_kernel(kappa):
    f = draw(CIRCLE, kappa=kappa)
    r = torch.linspace(0.0, 1.0, 11)
    values = f(r[:, None])
    empirical = (values[0] * values).mean(-1)
    target = wrapped_correlation(r, f.l[:, 0, 0]).mean(0)
    assert torch.allclose(empirical, target, atol=0.06)


def test_padding_keeps_unit_variance_up_to_the_walls():
    x = torch.tensor([[-1.0], [0.0], [1.0]])
    variance = (draw(INTERVAL, pad=True)(x) ** 2).mean(-1)
    assert torch.allclose(variance, torch.ones(3), atol=0.08)


def test_unpadded_box_mean_variance_is_one():
    x = torch.linspace(-1.0, 1.0, 201)[:, None]
    variance = (draw(INTERVAL, pad=False)(x) ** 2).mean(-1)
    assert abs(float(variance.mean()) - 1) < 0.06


def test_centres_fill_one_stratum_each():
    f = draw(INTERVAL, n=5, m=8, d=3)
    strata = torch.floor((f.x + 1) / 2 * 8)
    assert torch.equal(
        strata.sort(dim=-2).values, torch.arange(8.0)[:, None].expand(5, 8, 3)
    )


@pytest.mark.parametrize(
    "hyperprior", [sampling.LogUniform(), sampling.DimensionScaledLogNormal()]
)
def test_widths_respect_the_coverage_floor(hyperprior):
    m, d = 8, 4
    f = draw(rkhs.Domain(), n=256, m=m, d=d, hyperprior=hyperprior)
    floor = sampling.lambda_floor(m, d, rkhs.Domain())
    assert bool((2 * f.l >= floor * (1 - 1e-9)).all())
    assert bool((f.l == f.l[..., :1, :]).all())


def test_high_dimension_draws_stay_finite():
    f = draw(
        rkhs.Domain(), n=16, m=8, d=27, hyperprior=sampling.DimensionScaledLogNormal()
    )
    assert bool(torch.isfinite(f(torch.zeros(4, 27))).all())
    assert math.isfinite(float(f.a.abs().max()))


@pytest.mark.parametrize("domain", [INTERVAL, CIRCLE])
@pytest.mark.parametrize("pad", [False, True])
def test_amplitude_bound_holds_nearly_every_draw(domain, pad):
    f = draw(domain, pad=pad)
    bound = sampling.amplitude_bound(32, 1, domain, pad=pad)
    assert float((f.a.abs() > bound).float().mean()) < 1e-3
