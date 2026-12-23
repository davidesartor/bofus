"""Distances between RBF mixtures for the GP: ambient RKHS, L2 on the box, or BoTorch's ARD."""

from dataclasses import dataclass
from typing import Optional

import torch
from jaxtyping import Float
from torch import Tensor

from . import gp, rkhs, utils
from .spaces import Draw, Space
from .utils import DTYPE

# (features(u1, u2) on unit-cube parameters, their number) for gp.fit
Features = tuple[gp.Features, int]


@dataclass(frozen=True)
class RKHS:
    """Distances in the ambient RKHS at squared lengthscale l0 (default the space's smallest)."""

    l0: Optional[float] = None

    def build(self, space: Space, draw: Draw, seed: int) -> Features:
        l0 = space.l_min if self.l0 is None else self.l0
        return distance_features(space, draw, seed, l0)


@dataclass(frozen=True)
class L2:
    """Distances in L2 on the box."""

    def build(self, space: Space, draw: Draw, seed: int) -> Features:
        return distance_features(space, draw, seed, None)


@dataclass(frozen=True)
class ARD:
    """BoTorch's ARD kernel on the parameters."""

    def build(self, space: Space, draw: Draw, seed: int) -> None:
        return None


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
