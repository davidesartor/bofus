"""Functional sampling: RBF mixtures whose draws match a hierarchical unit-variance RBF GP."""

import math
from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

from . import utils
from .rkhs import Domain, RBFMixture
from .utils import DTYPE

# wrapped atoms: image sum while W^2 / (4 l) >= pi, Poisson sum beyond; both converge as exp(-pi n^2)
TERMS = torch.arange(-4.0, 5.0, dtype=DTYPE)
# default amplitude box, in prior standard deviations
AMPLITUDE_SDS = 4.0


def widths(d: int, domain: Domain) -> Float[Tensor, "d"]:
    """Box width hi - lo per dimension."""
    lo, hi = domain.bounds
    return torch.broadcast_to(hi - lo, (d,))


def periodic_mask(d: int, domain: Domain) -> torch.Tensor:
    """Boolean (d,) mask of the dimensions that wrap."""
    if domain.periodic is None:
        return torch.zeros(d, dtype=torch.bool)
    return torch.as_tensor(domain.periodic, dtype=torch.bool)


def lambda_floor(
    m: int, d: int, domain: Domain, coverage: float = 1.0
) -> Float[Tensor, "d"]:
    """Smallest squared lengthscale m atoms cover: m prod_j sqrt(pi lambda_j) / W_j = coverage."""
    return widths(d, domain) ** 2 / math.pi * (coverage / m) ** (2 / d)


def coverage_lengthscale(
    m: int, d: int, domain: Domain, coverage: float = 1.0
) -> Float[Tensor, "d"]:
    """Atom squared lengthscale l = lambda / 2 at the floor: the narrowest scale m atoms cover."""
    return lambda_floor(m, d, domain, coverage) / 2


@dataclass(frozen=True)
class LogUniform:
    """Squared lengthscales log-uniform on [floor, upper W^2] per dimension of width W."""

    upper: float = 0.25

    def icdf(
        self,
        u: Float[Tensor, "*b d"],
        floor: Float[Tensor, "d"],
        width: Float[Tensor, "d"],
    ) -> Float[Tensor, "*b d"]:
        hi = torch.maximum(self.upper * width**2, floor)
        return floor * (hi / floor) ** u


@dataclass(frozen=True)
class DimensionScaledLogNormal:
    """Hvarfner et al. (2024): lengthscale / W ~ LogNormal(sqrt 2 + log(d) / 2, sqrt 3), above the floor."""

    def icdf(
        self,
        u: Float[Tensor, "*b d"],
        floor: Float[Tensor, "d"],
        width: Float[Tensor, "d"],
    ) -> Float[Tensor, "*b d"]:
        d = width.shape[-1]
        mu, sigma = math.sqrt(2) + 0.5 * math.log(d), math.sqrt(3)
        normal = torch.distributions.Normal(
            torch.zeros((), dtype=DTYPE), torch.ones((), dtype=DTYPE)
        )
        p_floor = normal.cdf((0.5 * torch.log(floor / width**2) - mu) / sigma)
        p = (p_floor + u * (1 - p_floor)).clamp(max=1 - utils.eps(DTYPE))
        return width**2 * torch.exp(2 * (mu + sigma * normal.icdf(p)))


Hyperprior = LogUniform | DimensionScaledLogNormal


def log_atom_energy(
    l: Float[Tensor, "*b m d"],
    width: Float[Tensor, "d"],
    periodic: torch.Tensor,
    pad: bool,
) -> Float[Tensor, "*b m"]:
    """log Var of one unit-amplitude atom with a uniform centre: per dimension the wrapped
    energy on periodic dims, the padded-box energy (pad) or the in-box mean energy otherwise.
    """
    # periodic: sqrt(pi l) / W sum_n exp(-n^2 W^2 / (4 l)), or its Poisson dual
    narrow = l <= width**2 / (4 * math.pi)
    l_images, l_harmonics = torch.where(narrow, l, 1.0), torch.where(narrow, 1.0, l)
    images = (
        torch.sqrt(math.pi * l_images)
        / width
        * torch.exp(
            -(TERMS**2) * width[..., None] ** 2 / (4 * l_images[..., None])
        ).sum(-1)
    )
    harmonics = (
        2
        * math.pi
        * l_harmonics
        / width**2
        * torch.exp(
            -4 * math.pi**2 * TERMS**2 * l_harmonics[..., None] / width[..., None] ** 2
        ).sum(-1)
    )
    wrapped = torch.where(narrow, images, harmonics)

    if pad:
        # centres on the box padded by 2 sqrt(l) per side: the erf wall factor is ~1 inside the box
        bounded = torch.sqrt(math.pi * l) / (width + 4 * torch.sqrt(l))
    else:
        # exp(-u^2 / l) averaged over two uniform points of the box, r = l / (W / 2)^2
        r = l / (width / 2) ** 2
        flat = torch.sqrt(math.pi * r) * torch.special.erf(2 / torch.sqrt(r))
        ramp = 0.5 * r * torch.expm1(-4 / r)
        bounded = (flat + ramp) / 2

    return torch.log(torch.where(periodic, wrapped, bounded)).sum(-1)


def amplitude_scale(
    l: Float[Tensor, "*b m d"], m: int, domain: Domain, pad: bool = False
) -> Float[Tensor, "*b m"]:
    """Prior amplitude sd 1 / sqrt(m e(l)) of atoms with squared lengthscales l."""
    d = l.shape[-1]
    log_energy = log_atom_energy(l, widths(d, domain), periodic_mask(d, domain), pad)
    return torch.exp(-0.5 * (math.log(m) + log_energy))


def amplitude_bound(
    m: int,
    d: int,
    domain: Domain,
    coverage: float = 1.0,
    pad: bool = False,
    sds: float = AMPLITUDE_SDS,
) -> float:
    """sds standard deviations of the widest matched amplitude law, that of atoms at the floor.
    About sds 2^(d/4) / sqrt(coverage) on an interval: a fixed box clips draws as d grows.
    """
    l = coverage_lengthscale(m, d, domain, coverage)
    return sds * float(amplitude_scale(l[None], m, domain, pad))


def latin_hypercube(
    shape: tuple[int, ...], generator: torch.Generator | None = None
) -> Float[Tensor, "*b m d"]:
    """Points of the unit cube, one per stratum of each dimension along the m axis."""
    strata = torch.argsort(torch.rand(shape, generator=generator, dtype=DTYPE), dim=-2)
    return (strata + torch.rand(shape, generator=generator, dtype=DTYPE)) / shape[-2]


def sample_functions(
    shape: tuple[int, ...],
    domain: Domain = Domain(),
    hyperprior: Hyperprior = LogUniform(),
    kappa: float = 1.0,
    coverage: float = 1.0,
    pad: bool = False,
    stratify: bool = True,
    generator: torch.Generator | None = None,
) -> RBFMixture:
    """Draw mixtures of shape (*b, m, d) whose covariance is E_pi[k_(kappa lambda)], unit variance.
    One lambda ~ hyperprior (floored at coverage) per draw, atoms of l = kappa lambda / 2 and
    amplitudes N(0, 1 / (m e(l))). stratify: Sobol on lambda across draws, LHS centres within one.
    pad: centres spill 2 sqrt(l) past bounded walls (flat variance up to them); else the box mean is 1.
    """
    *b, m, d = shape
    n = math.prod(b)
    width = widths(d, domain)
    periodic = periodic_mask(d, domain)

    # one squared lengthscale per draw, shared by its atoms
    if stratify:
        u = utils.sobol_sample((n, d), generator=generator)
    else:
        u = torch.rand(n, d, generator=generator, dtype=DTYPE)
    lam = hyperprior.icdf(u, lambda_floor(m, d, domain, coverage), width)
    l = (kappa * lam / 2).reshape(*b, 1, d).expand(*b, m, d).clone()

    # centres in the box, or the padded box on bounded dims
    if stratify:
        unit = latin_hypercube((*b, m, d), generator=generator)
    else:
        unit = torch.rand(*b, m, d, generator=generator, dtype=DTYPE)
    lo, _ = domain.bounds
    spill = torch.where(periodic | (not pad), 0.0, 2 * torch.sqrt(l))
    x = lo - spill + unit * (width + 2 * spill)

    # amplitude variance 1 / (m e(l)): every draw has unit variance whatever its lambda
    noise = torch.randn(*b, m, generator=generator, dtype=DTYPE)
    return RBFMixture(l, x, noise * amplitude_scale(l, m, domain, pad), domain)
