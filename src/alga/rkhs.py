import dataclasses
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from types import GenericAlias
from typing import Optional, Self

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor

from . import utils
from .utils import DTYPE

# (lo, hi) of the squared lengthscales and of the amplitudes
LRange = tuple[float | Float[Tensor, "d"], float | Float[Tensor, "d"]]
ARange = tuple[float | Float[Tensor, ""], float | Float[Tensor, ""]]

# atom pairs per chunk when comparing mixtures: bounds the (pairs, m1, m2, d) temporaries
CHUNK = 1 << 22


@dataclass(frozen=True)
class Domain:
    """The box [lo, hi] (a float, or one per dimension) wrapping on the periodic dims.
    Static and hashable: give floats and tuples, not tensors."""

    lo: float | tuple[float, ...] = -1.0
    hi: float | tuple[float, ...] = 1.0
    periodic: tuple[bool, ...] | None = None

    @cached_property
    def bounds(self) -> tuple[Float[Tensor, "*d"], Float[Tensor, "*d"]]:
        return utils.as_tensor(self.lo), utils.as_tensor(self.hi)

    @cached_property
    def max_half_width(self) -> float:
        return float(np.max((np.asarray(self.hi) - np.asarray(self.lo)) / 2))


def default_l_range(
    d: int, domain: Domain, l_range: LRange | tuple[None, None] = (None, None)
) -> LRange:
    """Squared lengthscale bounds, None defaulting to 1e-3 w^2 and d w^2 for the largest box
    half-width w (the coverage lengthscale of the prior grows linearly with d)."""
    w2 = domain.max_half_width**2
    l_min = 1e-3 * w2 if l_range[0] is None else l_range[0]
    l_max = d * w2 if l_range[1] is None else l_range[1]
    return l_min, l_max


@dataclass(frozen=True)
class RBFMixture:
    """RBF mixture f = sum_i a_i prod_j phi(x_j - x_ij; l_ij) on a domain. Its batch shape *b
    leads l, x and a: indexing, unsqueeze, expand, detach, stack and cat act on *b only."""

    l: Float[Tensor, "*b m d"]
    x: Float[Tensor, "*b m d"]
    a: Float[Tensor, "*b m"]
    domain: Domain = Domain()

    @classmethod
    def __class_getitem__(cls, shape: str) -> GenericAlias:
        """Shape annotation RBFMixture["*b m d"], documentation only."""
        return GenericAlias(cls, shape)

    @property
    def batch_shape(self) -> torch.Size:
        return self.a.shape[:-1]

    def replace(self, **changes) -> Self:
        """A copy with some fields replaced, e.g. f.replace(a=...)."""
        return dataclasses.replace(self, **changes)

    def map(self, fn: Callable[[Tensor], Tensor]) -> Self:
        """fn applied to each of l, x and a; it must act on the leading batch dims only."""
        return self.replace(l=fn(self.l), x=fn(self.x), a=fn(self.a))

    def __getitem__(self, index) -> Self:
        """Index the batch dims, e.g. f[0], f[:, None] or f[i, j] with index tensors."""
        return self.map(lambda v: v[index])

    def unsqueeze(self, dim: int) -> Self:
        """Insert a batch dim of size 1, dim counted within *b as in torch.unsqueeze."""
        dim = dim % (len(self.batch_shape) + 1)
        return self.map(lambda v: v.unsqueeze(dim))

    def expand(self, *shape: int) -> Self:
        """Broadcast the batch shape to shape, as views."""
        return self.map(lambda v: v.expand(*shape, *v.shape[len(self.batch_shape) :]))

    def detach(self) -> Self:
        return self.map(Tensor.detach)

    @classmethod
    def stack(cls, fs: Sequence[Self]) -> Self:
        """Stack mixtures on one domain along a new leading batch dim."""
        return cls._join(torch.stack, fs)

    @classmethod
    def cat(cls, fs: Sequence[Self]) -> Self:
        """Concatenate mixtures on one domain along the leading batch dim."""
        return cls._join(torch.cat, fs)

    @classmethod
    def _join(cls, join: Callable[[list[Tensor]], Tensor], fs: Sequence[Self]) -> Self:
        domain = fs[0].domain
        if any(f.domain != domain for f in fs):
            raise ValueError(f"functions on different domains: {[f.domain for f in fs]}")
        l, x, a = (join([getattr(f, name) for f in fs]) for name in ("l", "x", "a"))
        return cls(l, x, a, domain)

    def __call__(self, x: Float[Tensor, "*n d"]) -> Float[Tensor, "..."]:
        """Evaluate f at points x of shape (*n, d), giving (*n, *b). Periodic dimensions wrap."""
        x = torch.as_tensor(x, dtype=self.x.dtype)
        *n, d = x.shape
        x = x.reshape(*n, *(1,) * (self.a.dim() - 1), 1, d)
        rbfs = torch.exp(log_rbf(x - self.x, self.l, self.domain))
        return torch.sum(self.a * rbfs, dim=-1)

    @classmethod
    def sample(
        cls,
        shape: tuple[int, ...],
        domain: Domain = Domain(),
        l_range: LRange | tuple[None, None] = (None, None),
        a_range: Optional[ARange] = None,
        coverage: float = 1.0,
        generator: torch.Generator | None = None,
        pad: bool = False,
    ) -> Self:
        """Draw mixtures of shape (*b, m, d) from alga.sampling.sample_functions, then clip l and a
        to their ranges (l_range entries None default as in default_l_range, a_range to
        sampling.amplitude_bound)."""
        from .sampling import amplitude_bound, sample_functions

        m, d = shape[-2:]
        l_min, l_max = (utils.as_tensor(v) for v in default_l_range(d, domain, l_range))
        if a_range is None:
            bound = amplitude_bound(m, d, domain, coverage, pad)
            a_range = (-bound, bound)
        a_min, a_max = (utils.as_tensor(v) for v in a_range)
        f = sample_functions(
            shape, domain, coverage=coverage, pad=pad, generator=generator
        )
        return cls(f.l.clamp(l_min, l_max), f.x, f.a.clamp(a_min, a_max), domain)


def log_rbf(
    x: Float[Tensor, "... d"],
    l: Float[Tensor, "... d"],
    domain: Domain,
    expansion_terms: int = 3,
) -> Float[Tensor, "..."]:
    """log prod_j exp(-0.5 * x_j^2 / l_j), repeated with period hi_j - lo_j on periodic dims.
    Chooses the periodic evaluation path such that the error is below ~exp(-pi (terms + 1/2)^2).
    """
    periodic = domain.periodic
    if periodic is None or not any(periodic):
        return -0.5 * torch.sum(x**2 / l, dim=-1)

    # only the dimensions that wrap pay for the periodic series
    # static index lists, not boolean masks, so torch.compile traces without a graph break
    wraps = [j for j, p in enumerate(periodic) if p]
    straight = [j for j, p in enumerate(periodic) if not p]
    x, l = torch.broadcast_tensors(x, l)
    line = -0.5 * torch.sum(x[..., straight] ** 2 / l[..., straight], dim=-1)
    l, x = l[..., wraps], x[..., wraps]
    lo, hi = domain.bounds
    period = torch.broadcast_to(hi - lo, (len(periodic),))[wraps]

    # angle in [-pi, pi] and angular variance on the circle, each path sanitized for the other
    theta = 2 * torch.pi * x / period
    theta = theta - 2 * torch.pi * torch.round(theta / (2 * torch.pi))
    s = (2 * torch.pi / period) ** 2 * l
    narrow = s < 2 * torch.pi
    s_images, s_harmonics = torch.where(narrow, s, 1.0), torch.where(
        narrow, 2 * torch.pi, s
    )

    # narrow atoms: nearest images, error ~exp(-2 pi^2 (terms + 1/2)^2 / s). Relative to the
    # central one, image +-n weighs e_n = exp(-2 pi n (pi n +- theta) / s) <= 1, built by the
    # recurrence e_n = e_(n-1) r a^(2(n-1)) from three exponentials
    a = torch.exp(-2 * torch.pi**2 / s_images)
    images = torch.ones_like(theta)
    for r in (
        torch.exp(-2 * torch.pi * (torch.pi + theta) / s_images),
        torch.exp(-2 * torch.pi * (torch.pi - theta) / s_images),
    ):
        e, step = torch.ones_like(theta), r
        for _ in range(expansion_terms):
            e = e * step
            images = images + e
            step = step * a**2
    images = -0.5 * theta**2 / s_images + torch.log(images)

    # wide atoms: Poisson dual Fourier series, error ~exp(-(terms + 1)^2 s / 2); its terms
    # q^(n^2) cos(n theta) by the same recurrence and Chebyshev's cos((n + 1) theta)
    q = torch.exp(-0.5 * s_harmonics)
    cos1 = torch.cos(theta)
    c_prev, c, w, step = torch.ones_like(theta), cos1, q, q**3
    harmonics = torch.ones_like(theta)
    for _ in range(expansion_terms):
        harmonics = harmonics + 2 * w * c
        c_prev, c = c, 2 * cos1 * c - c_prev
        w, step = w * step, step * q**2
    harmonics = 0.5 * torch.log(s_harmonics / (2 * torch.pi)) + torch.log(harmonics)

    circle = torch.where(narrow, images, harmonics)
    return line + torch.sum(circle, dim=-1)


def inner(
    f1: RBFMixture["*b m1 d"],
    f2: RBFMixture["*b m2 d"],
    l0: Float[Tensor, "d"] | None,
) -> Float[Tensor, "*b"]:
    """Inner product in the rkhs of phi(.; l0) on the functions' box, in L2 if l0 is None.
    Batch shapes broadcast; pairs are compared in chunks so the temporaries stay bounded.
    """
    if f1.domain != f2.domain:
        raise ValueError(f"functions on different domains: {f1.domain} and {f2.domain}")
    batch = torch.broadcast_shapes(f1.batch_shape, f2.batch_shape)
    (m1, d), m2 = f1.x.shape[-2:], f2.x.shape[-2]

    # views on the broadcast batch: chunks gather only their pairs
    shape = batch or (1,)
    first, second = f1.expand(*shape), f2.expand(*shape)
    n, size = math.prod(shape), max(1, CHUNK // (m1 * m2 * d))
    if n <= size:  # one chunk: flatten the batch, no gather
        g1 = first.map(lambda v: v.reshape(n, *v.shape[len(shape) :]))
        g2 = second.map(lambda v: v.reshape(n, *v.shape[len(shape) :]))
        return _fresh_inner(g1, g2, l0).reshape(batch)
    chunks = []
    for start in range(0, n, size):
        index = torch.unravel_index(torch.arange(start, min(start + size, n)), shape)
        g1, g2 = first[index], second[index]
        chunks.append(_fresh_inner(g1, g2, l0))
    return torch.cat(chunks).reshape(batch)


def _fresh_inner(
    f1: RBFMixture["B m1 d"], f2: RBFMixture["B m2 d"], l0: Float[Tensor, "d"] | None
) -> Float[Tensor, "B"]:
    """_inner on fresh copies: views make torch.compile guard on their strides and recompile."""
    l1, x1, a1, l2, x2, a2 = (v.clone() for v in (f1.l, f1.x, f1.a, f2.l, f2.x, f2.a))
    return _inner(l1, x1, a1, l2, x2, a2, l0, f1.domain)


@torch.compile(dynamic=True)
def _inner(
    l1: Float[Tensor, "B m1 d"],
    x1: Float[Tensor, "B m1 d"],
    a1: Float[Tensor, "B m1"],
    l2: Float[Tensor, "B m2 d"],
    x2: Float[Tensor, "B m2 d"],
    a2: Float[Tensor, "B m2"],
    l0: Float[Tensor, "d"] | None,
    domain: Domain,
) -> Float[Tensor, "B"]:
    """inner on flat batches.
    RBF are analytic, so the rkhs inner product on the box is an isometry of the one on the line.
    See Steinwart, Hush, Scovel 2006, https://doi.org/10.1109/TIT.2006.881713
    The L2 inner product is scaled by 1 / sqrt(2 pi) per dimension.
    """
    TINY = utils.tiny(x1.dtype)
    lo, hi = domain.bounds
    periodic = domain.periodic

    # atom pairs on (B, m1, m2, d)
    l1, x1 = l1[:, :, None, :], x1[:, :, None, :]
    l2, x2 = l2[:, None, :, :], x2[:, None, :, :]
    wraps = (
        torch.zeros(x1.shape[-1], dtype=torch.bool)
        if periodic is None
        else torch.as_tensor(periodic)
    )

    if l0 is None:  # L2 inner product, scaled by 1 / sqrt(2 pi)^d
        # box dimensions keep only the mass of each atom product N(mu, s) inside [lo, hi]
        ls = l1 + l2
        mu = (l2 * x1 + l1 * x2) / ls
        root_2s = torch.sqrt(2.0 * l1 * l2 / ls)
        mass = 0.5 * (
            torch.special.erf((hi - mu) / root_2s)
            - torch.special.erf((lo - mu) / root_2s)
        )
        mass = torch.clamp(mass, min=TINY)  # finite log for atoms off the box
        # per-atom logs, one log per atom pair for the shared lengthscales
        log_scale = 0.5 * (
            torch.log(l1).sum(-1)
            + torch.log(l2).sum(-1)
            - torch.log(torch.prod(ls, -1))
        )
        log_scale = log_scale + torch.where(wraps, 0.0, torch.log(mass)).sum(-1)
        valid = torch.ones(x1.shape[0], dtype=torch.bool)
    else:
        # deconvolved atom variances, patched where an atom does not fit the ambient rkhs
        v1 = l1 - l0 / 2
        v2 = l2 - l0 / 2
        valid = ((v1 > 0.0) & (v2 > 0.0)).flatten(1).all(-1)
        ls = torch.where(v1 > 0.0, v1, 1.0) + torch.where(v2 > 0.0, v2, 1.0)
        # sum_j log(l1 l2 / (l0 ls)) / 2 with per-atom logs and one log per atom pair
        log_l = torch.log(l1).sum(-1) + torch.log(l2).sum(-1) - torch.log(l0).sum()
        log_scale = 0.5 * (log_l - torch.log(torch.prod(ls, -1)))

    # inner kernel matrix, infinite if any atom falls outside the ambient rkhs
    K = torch.exp(log_scale + log_rbf(x1 - x2, ls, domain))
    k = torch.einsum("bij,bi,bj->b", K, a1, a2)
    return torch.where(valid, k, torch.inf)


def distance(
    f1: RBFMixture["*b m1 d"],
    f2: RBFMixture["*b m2 d"],
    l0: Float[Tensor, "d"] | None,
) -> Float[Tensor, "*b"]:
    """Distance between RBF mixtures in the rkhs of phi(.; l0), in L2 on the box if l0 is None."""
    d2 = inner(f1, f1, l0) + inner(f2, f2, l0) - 2.0 * inner(f1, f2, l0)
    return utils.safe_sqrt(torch.nan_to_num(d2, nan=torch.inf))  # inf - inf gives nan


def pairwise_squared_distance(
    l0: Float[Tensor, "d"] | None,
    f1: RBFMixture["*b n1 o m d"],
    f2: RBFMixture["*b n2 o m d"] | None = None,
    norm2: Float[Tensor, "*b n2 o"] | None = None,
) -> Float[Tensor, "*b n1 n2 o"]:
    """Squared distances between two sets of functions, per output, in the rkhs of ambient
    lengthscale l0 (in L2 on the box if l0 is None); f2 None compares f1 with itself.
    norm2: inner(f2, f2, l0) when already known (e.g. cached for the training set)."""
    same = f2 is None
    f2 = f1 if same else f2
    norm1 = inner(f1, f1, l0)
    if norm2 is None:
        norm2 = norm1 if same else inner(f2, f2, l0)
    cross = inner(f1.unsqueeze(-2), f2.unsqueeze(-3), l0)
    d2 = norm1.unsqueeze(-2) + norm2.unsqueeze(-3) - 2.0 * cross
    d2 = torch.nan_to_num(d2, nan=torch.inf)
    # roundoff below 0 reads as 0 but keeps its derivatives (pullback_metric at u = u0)
    d2 = torch.where(d2 < 0.0, d2 - d2.detach(), d2)
    if same:  # floating point does not cancel exactly on the diagonal
        n = d2.shape[-2]
        d2 = torch.where(torch.eye(n, dtype=torch.bool)[..., None], 0.0, d2)
    return d2
