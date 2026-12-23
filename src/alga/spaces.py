"""Parameter spaces of RBF mixtures and their draws.

A space (AtomSpace or AmplitudeSpace) maps parameter vectors z in a box to functions; a draw
samples z for the design and the raw samples. FreeAtoms, FixedAmplitudes, Prior and Uniform are
their problem-agnostic specs, which alga.methods.Method combines and Optimizer builds.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Callable, Optional, Protocol

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor

from . import rkhs, sampling, utils
from .utils import DTYPE

# draw(generator, n) -> n parameter vectors; generator None draws from torch's global RNG
Draw = Callable[[torch.Generator | None, int], Float[Tensor, "n p"]]


def fixed_basis(
    seed: int,
    d: int,
    k: int,
    m: int,
    domain: rkhs.Domain = rkhs.Domain(),
    l_range: rkhs.LRange | tuple[None, None] = (None, None),
) -> rkhs.RBFMixture["k m d"]:
    """m RBF atoms per output at scrambled Sobol centers, all with the sampler's coverage
    lengthscale for m atoms on the domain (sampling.coverage_lengthscale, clipped to l_range as
    rkhs.default_l_range), and zero amplitudes: set them with basis.replace(a=...).
    """
    l_min, l_max = (
        utils.as_tensor(v) for v in rkhs.default_l_range(d, domain, l_range)
    )
    l = sampling.coverage_lengthscale(m, d, domain).clamp(l_min, l_max)
    u = utils.sobol_sample((m, k, d), utils.seeded(seed, 1))
    x = utils.rescale(u.transpose(0, 1), *domain.bounds)
    return rkhs.RBFMixture(
        l.expand(k, m, d).clone(), x, torch.zeros(k, m, dtype=DTYPE), domain
    )


@dataclass(frozen=True)
class AtomSpace:
    """z = (log l, x, a) of m atoms per output, amplitudes last; a single-point l_range
    (l, l) shares that squared lengthscale and drops log l from z. By default a counts prior
    sds of its own atom (a * sampling.amplitude_scale(l)) in +-sampling.AMPLITUDE_SDS; an
    explicit a_range bounds raw amplitudes. pad lets centres leave bounded dims by 2 sqrt(l_max)."""

    d: int
    k: int
    m: int
    domain: rkhs.Domain = rkhs.Domain()
    l_range: rkhs.LRange | tuple[None, None] = (None, None)  # as rkhs.default_l_range
    a_range: Optional[tuple[float, float]] = None
    pad: bool = False

    @cached_property
    def l_bounds(self) -> tuple[float, float]:
        l_min, l_max = rkhs.default_l_range(self.d, self.domain, self.l_range)
        return float(l_min), float(l_max)

    @cached_property
    def l_min(self) -> float:
        return self.l_bounds[0]

    @cached_property
    def a_bounds(self) -> tuple[float, float]:
        if self.a_range is not None:
            return self.a_range
        return -sampling.AMPLITUDE_SDS, sampling.AMPLITUDE_SDS

    def _amplitude_scale(self, l: Float[Tensor, "*s k m d"]) -> Float[Tensor, "*s k m"]:
        if self.a_range is not None:
            return torch.ones(l.shape[:-1], dtype=DTYPE)
        return sampling.amplitude_scale(l, self.m, self.domain, self.pad)

    @cached_property
    def n_l(self) -> int:
        l_min, l_max = self.l_bounds
        return 0 if l_min == l_max else self.k * self.m * self.d

    @cached_property
    def lo(self) -> Float[Tensor, "p"]:
        return self._box(0)

    @cached_property
    def hi(self) -> Float[Tensor, "p"]:
        return self._box(1)

    def _box(self, side: int) -> Float[Tensor, "p"]:
        k, m, d = self.k, self.m, self.d
        bounded = ~sampling.periodic_mask(d, self.domain)
        spill = 2 * np.sqrt(self.l_bounds[1]) * (bounded & self.pad).to(DTYPE)
        wall = self.domain.bounds[side] + (2 * side - 1) * spill
        x = torch.broadcast_to(wall, (k, m, d)).reshape(-1)
        log_l = torch.full((self.n_l,), float(np.log(self.l_bounds[side])), dtype=DTYPE)
        a = torch.full((k * m,), float(self.a_bounds[side]), dtype=DTYPE)
        return torch.cat([log_l, x, a])

    def to_function(self, z: Float[Tensor, "*s p"]) -> rkhs.RBFMixture["*s k m d"]:
        *s, _ = z.shape
        k, m, d, n_l = self.k, self.m, self.d, self.n_l
        n_x = k * m * d
        log_l, x, a = z[..., :n_l], z[..., n_l : n_l + n_x], z[..., n_l + n_x :]
        if n_l == 0:
            l = torch.full((*s, k, m, d), self.l_bounds[0], dtype=DTYPE)
        else:
            l = torch.exp(log_l).reshape(*s, k, m, d)
        x, a = x.reshape(*s, k, m, d), a.reshape(*s, k, m)
        return rkhs.RBFMixture(l, x, a * self._amplitude_scale(l), self.domain)

    def from_function(self, f: rkhs.RBFMixture["n k m d"]) -> Float[Tensor, "n p"]:
        n = f.batch_shape[0]
        log_l = [] if self.n_l == 0 else [torch.log(f.l).reshape(n, -1)]
        a = f.a / self._amplitude_scale(f.l)
        return torch.cat([*log_l, f.x.reshape(n, -1), a.reshape(n, -1)], dim=1)


@dataclass(frozen=True)
class AmplitudeSpace:
    """z = the amplitudes of a fixed basis (e.g. fixed_basis), in the box a_range
    (default sampling.amplitude_bound)."""

    basis: rkhs.RBFMixture["k m d"]
    a_range: Optional[tuple[float, float]] = None

    @cached_property
    def l_min(self) -> float:
        return float(rkhs.default_l_range(self.basis.x.shape[-1], self.basis.domain)[0])

    @cached_property
    def a_bounds(self) -> tuple[float, float]:
        if self.a_range is not None:
            return self.a_range
        _, m, d = self.basis.x.shape
        bound = sampling.amplitude_bound(m, d, self.basis.domain)
        return -bound, bound

    @cached_property
    def lo(self) -> Float[Tensor, "p"]:
        return torch.full((self.basis.a.numel(),), float(self.a_bounds[0]), dtype=DTYPE)

    @cached_property
    def hi(self) -> Float[Tensor, "p"]:
        return torch.full((self.basis.a.numel(),), float(self.a_bounds[1]), dtype=DTYPE)

    def to_function(self, z: Float[Tensor, "*s p"]) -> rkhs.RBFMixture["*s k m d"]:
        *s, _ = z.shape
        k, m, d = self.basis.x.shape
        l, x = (v.expand(*s, k, m, d) for v in (self.basis.l, self.basis.x))
        return rkhs.RBFMixture(l, x, z.reshape(*s, k, m), self.basis.domain)

    def from_function(self, f: rkhs.RBFMixture["n k m d"]) -> Float[Tensor, "n p"]:
        return f.a.reshape(f.batch_shape[0], -1)


Space = AtomSpace | AmplitudeSpace


@dataclass(frozen=True)
class FreeAtoms:
    """m free atoms per output (log l, x, a); shared_l fixes every squared lengthscale at the
    sampler's coverage lengthscale for m atoms. a_range None bounds each amplitude in prior sds
    of its own atom (AtomSpace), else raw amplitudes;
    pad lets centres leave bounded dims by 2 sqrt(l_max)."""

    m: int = 16
    l_range: rkhs.LRange | tuple[None, None] = (None, None)  # as rkhs.default_l_range
    a_range: Optional[tuple[float, float]] = None
    pad: bool = False
    shared_l: bool = False

    def build(self, d: int, k: int, domain: rkhs.Domain, seed: int) -> AtomSpace:
        l_range = self.l_range
        if self.shared_l:
            l = float(sampling.coverage_lengthscale(self.m, d, domain).max())
            l_range = (l, l)
        return AtomSpace(d, k, self.m, domain, l_range, self.a_range, self.pad)


@dataclass(frozen=True)
class FixedAmplitudes:
    """The amplitudes of m atoms per output of a fixed basis (fixed_basis, from seed)."""

    m: int = 16
    a_range: Optional[tuple[float, float]] = None

    def build(self, d: int, k: int, domain: rkhs.Domain, seed: int) -> AmplitudeSpace:
        basis = fixed_basis(seed, d, k, self.m, domain)
        return AmplitudeSpace(basis, self.a_range)


class DrawSpec(Protocol):
    def build(self, space: Space) -> Draw: ...


@dataclass(frozen=True)
class Prior:
    """Free atoms from the function-space sampler (rkhs.RBFMixture.sample) at the given coverage,
    clipped to the box."""

    coverage: float = 1.0

    def build(self, space: AtomSpace) -> Draw:
        a_range = space.a_range or (-float("inf"), float("inf"))

        def draw(generator: torch.Generator | None, n: int) -> Float[Tensor, "n p"]:
            s = space
            shape = (n, s.k, s.m, s.d)
            f = rkhs.RBFMixture.sample(
                shape, s.domain, s.l_bounds, a_range, self.coverage, generator, s.pad
            )
            return torch.clamp(s.from_function(f), s.lo, s.hi)

        return draw


@dataclass(frozen=True)
class Uniform:
    """Parameter vectors uniform in the space's box, as BoTorch would draw them."""

    def build(self, space: Space) -> Draw:
        def draw(generator: torch.Generator | None, n: int) -> Float[Tensor, "n p"]:
            lo, hi = space.lo, space.hi
            u = torch.rand(n, len(lo), generator=generator, dtype=DTYPE)
            return lo + (hi - lo) * u

        return draw
