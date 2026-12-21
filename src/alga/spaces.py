"""Parameter spaces of RBF mixtures, their draws and the GP's function-space features.

A space (AtomSpace or AmplitudeSpace) maps parameter vectors z in a box to functions, a draw
samples z for the design and the raw samples, and distance_features compares the functions.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Callable, Optional

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor

from . import gp, rkhs, sampling, utils
from .utils import DTYPE

# draw(generator, n) -> n parameter vectors; generator None draws from torch's global RNG
Draw = Callable[[torch.Generator | None, int], Float[Tensor, "n p"]]
# (features(u1, u2) on unit-cube parameters, their number) for gp.fit
Features = tuple[gp.Features, int]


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


def uniform_draw(space: Space) -> Draw:
    """Parameter vectors uniform in the space's box, as BoTorch would draw them."""

    def draw(generator: torch.Generator | None, n: int) -> Float[Tensor, "n p"]:
        lo, hi = space.lo, space.hi
        return lo + (hi - lo) * torch.rand(n, len(lo), generator=generator, dtype=DTYPE)

    return draw


def prior_draw(space: AtomSpace, coverage: float = 1.0) -> Draw:
    """Free atoms from the function-space sampler (rkhs.RBFMixture.sample), clipped to the box."""
    a_range = space.a_range or (-float("inf"), float("inf"))

    def draw(generator: torch.Generator | None, n: int) -> Float[Tensor, "n p"]:
        s = space
        shape = (n, s.k, s.m, s.d)
        f = rkhs.RBFMixture.sample(
            shape, s.domain, s.l_bounds, a_range, coverage, generator, s.pad
        )
        return torch.clamp(s.from_function(f), s.lo, s.hi)

    return draw


def _width_buckets(f: rkhs.RBFMixture["... n k m d"]) -> dict[int, Tensor]:
    """Rows of f by their live-atom count (nonzero amplitudes), rounded up to a power of two."""
    m = f.a.shape[-1]
    counts = (f.a != 0).sum(-1).amax(-1)
    counts = counts.reshape(-1, counts.shape[-1]).amax(0).clamp(min=1)
    widths = torch.clamp(2 ** torch.ceil(torch.log2(counts.to(DTYPE))), max=m).long()
    return {int(w): torch.nonzero(widths == w)[:, 0] for w in torch.unique(widths)}


def _compacted(
    f: rkhs.RBFMixture["... n k m d"], rows: Tensor, width: int
) -> rkhs.RBFMixture["... r k w d"]:
    """f at rows, keeping width atoms per output with the live ones first."""
    f = f.map(lambda v: v.index_select(len(f.batch_shape) - 2, rows))
    order = torch.argsort((f.a == 0).to(torch.int8), dim=-1, stable=True)[..., :width]
    take = lambda v: torch.gather(  # noqa: E731
        v, -2, order[..., None].expand(*order.shape, v.shape[-1])
    )
    return f.replace(l=take(f.l), x=take(f.x), a=torch.gather(f.a, -1, order))


def _compacted_squared_distance(
    l0: Float[Tensor, "d"] | None,
    f1: rkhs.RBFMixture["... n1 k m d"],
    f2: rkhs.RBFMixture["... n2 k m d"],
) -> Float[Tensor, "... n1 n2 k"]:
    """rkhs.pairwise_squared_distance with zero-amplitude atoms dropped (pruned atoms cost
    nothing), computed per pair of width buckets."""
    out = None
    for w1, rows1 in _width_buckets(f1).items():
        g1 = _compacted(f1, rows1, w1)
        for w2, rows2 in _width_buckets(f2).items():
            d2 = rkhs.pairwise_squared_distance(l0, g1, _compacted(f2, rows2, w2))
            if out is None:
                *batch, _, _, k = d2.shape
                n1, n2 = f1.batch_shape[-2], f2.batch_shape[-2]
                out = d2.new_zeros(*batch, n1, n2, k)
            out[..., rows1[:, None], rows2, :] = d2
    return out


def distance_features(
    space: Space, draw: Draw, seed: int, l0: float | None
) -> Features:
    """Squared function-space distances per output, in the ambient RKHS at squared lengthscale
    l0 or, for l0 None, in L2 on the box. Each output is divided by its mean over 64 reference
    draws times 1/6, the scale of one unit-interval coordinate (E[(u - v)^2] = 1/6)."""
    lo, hi = space.lo, space.hi
    n_reference = 64
    reference = draw(utils.seeded(seed, 1), n_reference)
    d = space.to_function(reference).x.shape[-1]
    l0_d = None if l0 is None else torch.full((d,), l0, dtype=DTYPE)

    # self inner products of the last constant z2 (the training set, while optimizing LogEI)
    cached: list[tuple[Tensor, Tensor]] = []

    def norms(z2: Float[Tensor, "... n2 p"], f2: rkhs.RBFMixture) -> Float[Tensor, "... n2 k"]:
        if z2.requires_grad:
            return rkhs.inner(f2, f2, l0_d)
        if cached and cached[0][0].shape == z2.shape and torch.equal(cached[0][0], z2):
            return cached[0][1]
        cached[:] = [(z2.detach().clone(), rkhs.inner(f2, f2, l0_d))]
        return cached[0][1]

    def raw(
        z1: Float[Tensor, "... n1 p"], z2: Float[Tensor, "... n2 p"]
    ) -> Float[Tensor, "... n1 n2 k"]:
        f1, f2 = space.to_function(z1), space.to_function(z2)
        if torch.any(f1.a == 0) or torch.any(f2.a == 0):
            return _compacted_squared_distance(l0_d, f1, f2)
        return rkhs.pairwise_squared_distance(l0_d, f1, f2, norms(z2, f2))

    d2 = raw(reference, reference)
    counted = ~torch.eye(n_reference, dtype=torch.bool)[..., None] & torch.isfinite(d2)
    scale = torch.where(counted, d2, 0.0).sum((0, 1)) / counted.sum((0, 1)) * 6.0

    def features(
        u1: Float[Tensor, "... n1 p"], u2: Float[Tensor, "... n2 p"]
    ) -> Float[Tensor, "... n1 n2 k"]:
        return raw(lo + u1 * (hi - lo), lo + u2 * (hi - lo)) / scale

    return features, d2.shape[-1]
