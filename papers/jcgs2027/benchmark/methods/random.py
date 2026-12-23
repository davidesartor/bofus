"""Random search references for the sampling study (E2 part B in the paper appendix): our prior,
uniform atoms, and GP sample paths as Shilton et al. and Kundu & Wycoff draw them."""

import dataclasses
import math

import torch
from jaxtyping import Float
from torch import Tensor

import alga
from alga import rkhs
from benchmark import X_RANGE, Oracle


def zero_function(oracle: Oracle, m: int = 16) -> rkhs.RBFMixture:
    """The first evaluation of every method, as a mixture of m atoms of amplitude zero."""
    shape = (oracle.k, m, oracle.d)
    return rkhs.RBFMixture(torch.ones(shape), torch.zeros(shape), torch.zeros(shape[:-1]), oracle.domain)


def run_prior(seed: int, oracle: Oracle, m: int = 16) -> None:
    """Random search: independent draws from the function-space prior, n_init at a time."""
    generator = torch.Generator().manual_seed(seed)
    oracle(zero_function(oracle, m))
    while True:
        shape = (oracle.n_init, oracle.k, m, oracle.d)
        fs = rkhs.RBFMixture.sample(shape, oracle.domain, generator=generator)
        for i in range(oracle.n_init):
            oracle(fs[i])


def run_uniform(seed: int, oracle: Oracle, m: int = 16) -> None:
    """Random search: free atoms drawn uniformly in the parameter box, as
    alga.spaces.Uniform().build(alga.spaces.AtomSpace(...)) draws them: log l uniform in [log 1e-3, log d],
    x uniform in the box, a uniform in alga's amplitude box (prior sds of each atom)."""
    k, d = oracle.k, oracle.d
    l_min, l_max = 1e-3, float(d)  # alga's default squared lengthscale range on [-1, 1]
    lo, hi = X_RANGE
    a_lo, a_hi = alga.spaces.AtomSpace(d, k, m, oracle.domain).a_bounds
    generator = torch.Generator().manual_seed(seed)
    oracle(zero_function(oracle, m))
    uniform = lambda shape, a, b: a + (b - a) * torch.rand(shape, generator=generator)  # noqa: E731
    while True:
        log_l = uniform((k, m, d), math.log(l_min), math.log(l_max))
        x = uniform((k, m, d), lo, hi)
        l = torch.exp(log_l)
        a = uniform((k, m), a_lo, a_hi) * alga.sampling.amplitude_scale(l, m, oracle.domain)
        oracle(rkhs.RBFMixture(l, x, a, oracle.domain))


@dataclasses.dataclass(frozen=True)
class FourierPath:
    """u(x) = sqrt(2 / n) sum_j w_j cos(omega_j . z(x) + b_j) per output: a random Fourier
    feature draw from a zero-mean, unit-variance Matern-5/2 GP. Periodic inputs enter as
    (cos, sin) of their angle, so the path wraps."""

    omega: Float[Tensor, "k n e"]
    b: Float[Tensor, "k n"]
    w: Float[Tensor, "k n"]
    periodic: tuple[bool, ...]

    def __call__(self, x: Float[Tensor, "... d"]) -> Float[Tensor, "... k"]:
        x = torch.as_tensor(x, dtype=self.w.dtype)
        wraps = torch.tensor(self.periodic)
        angle = torch.pi * x[..., wraps]  # X_RANGE has period 2
        z = torch.cat([x[..., ~wraps], torch.cos(angle), torch.sin(angle)], dim=-1)
        features = torch.cos(torch.einsum("kne,...e->...kn", self.omega, z) + self.b)
        return math.sqrt(2.0 / self.w.shape[-1]) * torch.sum(self.w * features, dim=-1)


def sample_path(
    generator: torch.Generator, d: int, k: int, periodic, lengthscale: float, n: int = 512
) -> FourierPath:
    """One path; Matern-5/2 spectral density: omega = g / sqrt(chi2_5 / 5) / lengthscale."""
    periodic = tuple(periodic) if periodic is not None else (False,) * d
    e = d + sum(periodic)
    nu = 2.5
    g = torch.randn(k, n, e, generator=generator)
    chi2 = torch.randn(k, n, 1, int(2 * nu), generator=generator).square().sum(-1)
    omega = g / torch.sqrt(chi2 / (2 * nu)) / lengthscale
    b = 2 * torch.pi * torch.rand(k, n, generator=generator)
    w = torch.randn(k, n, generator=generator)
    return FourierPath(omega, b, w, periodic)


def run_gp(seed: int, oracle: Oracle, l_range: tuple[float, float] = (0.05, 1.0)) -> None:
    """Random search over GP paths, the lengthscale of each draw log-uniform in l_range times
    the box width (no single lengthscale is right for every target)."""
    width = X_RANGE[1] - X_RANGE[0]
    generator = torch.Generator().manual_seed(seed)
    oracle(zero_function(oracle))
    log_lo, log_hi = math.log(l_range[0]), math.log(l_range[1])
    while True:
        log_l = log_lo + (log_hi - log_lo) * float(torch.rand((), generator=generator))
        oracle(sample_path(generator, oracle.d, oracle.k, oracle.periodic, width * math.exp(log_l)))
