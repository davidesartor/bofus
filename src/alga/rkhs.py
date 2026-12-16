import dataclasses
import math
from types import GenericAlias
from typing import Self

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor

from . import utils
from .utils import DTYPE

# (lo, hi) of the input box, of the squared lengthscales and of the amplitudes
XRange = tuple[float | Float[Tensor, "d"], float | Float[Tensor, "d"]]
LRange = tuple[float | Float[Tensor, "d"], float | Float[Tensor, "d"]]
ARange = tuple[float | Float[Tensor, ""], float | Float[Tensor, ""]]

# atom pairs per chunk when comparing mixtures: bounds the (pairs, m1, m2, d) temporaries
CHUNK = 1 << 22


def default_l_range(
    d: int, x_range: XRange, l_range: LRange | tuple[None, None] = (None, None)
) -> LRange:
    """Squared lengthscale bounds, None defaulting to 1e-3 w^2 and d w^2 for the largest box
    half-width w (the coverage lengthscale of the prior grows linearly with d)."""
    lo, hi = x_range
    w2 = float(np.max((np.asarray(hi) - np.asarray(lo)) / 2) ** 2)
    l_min = 1e-3 * w2 if l_range[0] is None else l_range[0]
    l_max = d * w2 if l_range[1] is None else l_range[1]
    return l_min, l_max


def static_range(x_range: XRange) -> tuple:
    """(lo, hi) as python floats, or tuples of floats per dimension: hashable, static."""

    def static(v) -> float | tuple[float, ...]:
        v = np.asarray(v, dtype=float)
        return float(v) if v.ndim == 0 else tuple(float(t) for t in v.ravel())

    lo, hi = x_range
    return static(lo), static(hi)


def static_periodic(periodic) -> tuple[bool, ...] | None:
    return None if periodic is None else tuple(bool(p) for p in periodic)


def as_tensor(v) -> Tensor:
    return torch.as_tensor(np.asarray(v, dtype=float), dtype=DTYPE)


@dataclasses.dataclass(frozen=True, eq=False)
class RBFMixture:
    """RBF mixture f = sum_i a_i prod_j phi(x_j - x_ij; l_ij) on the box x_range, wrapping
    on the periodic dimensions. l, x and a share any leading batch shape *b (f[i] indexes
    it); x_range and periodic are static.
    """

    l: Float[Tensor, "*b m d"]
    x: Float[Tensor, "*b m d"]
    a: Float[Tensor, "*b m"]
    x_range: XRange = (-1.0, 1.0)
    periodic: tuple[bool, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "x_range", static_range(self.x_range))
        object.__setattr__(self, "periodic", static_periodic(self.periodic))

    @classmethod
    def __class_getitem__(cls, shape: str) -> GenericAlias:
        """Shape annotation RBFMixture["*b m d"], documentation only."""
        return GenericAlias(cls, shape)

    def replace(self, **changes) -> Self:
        """A copy with some fields replaced, e.g. f.replace(a=...)."""
        return dataclasses.replace(self, **changes)

    def __getitem__(self, index) -> Self:
        """Index the leading batch dims, e.g. f[0] or f[:, None]."""
        return self.replace(l=self.l[index], x=self.x[index], a=self.a[index])

    def unsqueeze(self, dim: int) -> Self:
        """Insert a batch dim of size 1 at negative position dim of the batch shape."""
        if dim >= 0:
            raise ValueError(
                "dim counts from the end of the batch shape, it must be negative"
            )
        return self.replace(
            l=self.l.unsqueeze(dim - 2),
            x=self.x.unsqueeze(dim - 2),
            a=self.a.unsqueeze(dim - 1),
        )

    def detach(self) -> Self:
        return self.replace(l=self.l.detach(), x=self.x.detach(), a=self.a.detach())

    @classmethod
    def stack(cls, fs: list[Self]) -> Self:
        """Stack mixtures on one domain along a new leading batch dim."""
        l, x, a = (
            torch.stack([getattr(f, name) for f in fs]) for name in ("l", "x", "a")
        )
        return fs[0].replace(l=l, x=x, a=a)

    def __call__(self, x: Float[Tensor, "*n d"]) -> Float[Tensor, "..."]:
        """Evaluate f at points x of shape (*n, d), giving (*n, *b). Periodic dimensions wrap."""
        x = torch.as_tensor(x, dtype=self.x.dtype)
        *n, d = x.shape
        x = x.reshape(*n, *(1,) * (self.a.dim() - 1), 1, d)
        rbfs = torch.exp(log_rbf(x - self.x, self.l, self.x_range, self.periodic))
        return torch.sum(self.a * rbfs, dim=-1)

    @classmethod
    def sample(
        cls,
        shape: tuple[int, ...],
        x_range: XRange = (-1.0, 1.0),
        l_range: LRange | tuple[None, None] = (None, None),
        a_range: ARange = (-3.0, 3.0),
        sigma0: float = 1.0,
        coverage: float = 1.0,
        periodic: tuple[bool, ...] | None = None,
        generator: torch.Generator | None = None,
    ) -> Self:
        """Draw iid mixtures of shape (*b, m, d) on the box x_range (wrapping on the periodic
        dims) from the prior, then clip l and a to their ranges (l_range entries None default
        as in default_l_range).
        log l_j / w_j^2 ~ N(median, sigma0^2 / d) for half-widths w, the median solved so the atoms fill
        coverage of the box (m + 1) E[phi^2] = coverage. Amplitudes make the box mean of Var f(x) 1
        before clipping. Periodic dims use the energy of the wrapped atom (the sum of its images).
        """
        *b, m, d = shape
        l_min, l_max = (as_tensor(v) for v in default_l_range(d, x_range, l_range))
        a_min, a_max = (as_tensor(v) for v in a_range)
        lo, hi = (as_tensor(v) for v in x_range)
        half_width = (hi - lo) / 2
        sigma = sigma0 / math.sqrt(d)
        n_periodic = 0 if periodic is None else int(np.sum(periodic))

        def log_energy(log_median: Float[Tensor, "s"]) -> Float[Tensor, "s"]:
            """log E[phi^2] over the box and the log-normal l, depends only on r = l / w^2 per
            dimension: the sum over dimensions of each one's log energy."""
            z = torch.linspace(-6.0, 6.0, 512, dtype=DTYPE)
            weights = torch.softmax(-0.5 * z**2, dim=0)
            r = torch.exp(log_median[:, None] + sigma * z)

            # bounded: phi^2 = exp(-u^2 / r) averaged over the offset u of two uniform points,
            # density (2 - |u|) / 4
            flat = torch.sqrt(torch.pi * r) * torch.special.erf(2 / torch.sqrt(r))
            ramp = 0.5 * r * torch.expm1(-4 / r)
            bounded = (flat + ramp) / 2

            # periodic (period 2): the wrapped atom psi(u) = sum_k phi(u + 2k) squared, averaged
            # over a uniform offset on the circle: sqrt(pi r) / 2 sum_j exp(-j^2 / r), or by
            # Poisson summation (pi r / 2) sum_n exp(-pi^2 n^2 r); each series where it is short
            j = torch.arange(-4.0, 5.0, dtype=DTYPE)
            narrow = r < 1.0
            r_images, r_harmonics = torch.where(narrow, r, 1.0), torch.where(
                narrow, 1.0, r
            )
            images = (
                torch.sqrt(torch.pi * r_images)
                / 2
                * torch.exp(-(j**2) / r_images[..., None]).sum(-1)
            )
            harmonics = (
                torch.pi
                * r_harmonics
                / 2
                * torch.exp(-(torch.pi**2) * j**2 * r_harmonics[..., None]).sum(-1)
            )
            wrapped = torch.where(narrow, images, harmonics)

            return (d - n_periodic) * torch.log(
                bounded @ weights
            ) + n_periodic * torch.log(wrapped @ weights)

        # coverage median interpolated over a wide range of candidate medians
        candidates = torch.linspace(-20.0, 10.0, 512, dtype=DTYPE)
        log_target = math.log(coverage / (m + 1))
        log_median = float(
            np.interp(log_target, log_energy(candidates).numpy(), candidates.numpy())
        )

        # at the median m E[phi^2] = m coverage / (m + 1), the amplitude variance is its inverse
        normal = lambda *s: torch.randn(
            *s, generator=generator, dtype=DTYPE
        )  # noqa: E731
        l = half_width**2 * torch.exp(log_median + sigma * normal(*shape))
        x = lo + (hi - lo) * torch.rand(*shape, generator=generator, dtype=DTYPE)
        a = normal(*b, m) * math.sqrt((m + 1) / (m * coverage))
        return cls(l.clamp(l_min, l_max), x, a.clamp(a_min, a_max), x_range, periodic)


def log_rbf(
    x: Float[Tensor, "... d"],
    l: Float[Tensor, "... d"],
    x_range: XRange,
    periodic: tuple[bool, ...] | None = None,
    expansion_terms: int = 3,
) -> Float[Tensor, "..."]:
    """log prod_j exp(-0.5 * x_j^2 / l_j), repeated with period hi_j - lo_j on periodic dims.
    Chooses the periodic evaluation path such that the error is below ~exp(-pi (terms + 1/2)^2).
    """
    if periodic is None or not any(periodic):
        return -0.5 * torch.sum(x**2 / l, dim=-1)

    # only the dimensions that wrap pay for the periodic series
    wraps = torch.as_tensor(periodic)
    x, l = torch.broadcast_tensors(x, l)
    line = -0.5 * torch.sum(x[..., ~wraps] ** 2 / l[..., ~wraps], dim=-1)
    l, x = l[..., wraps], x[..., wraps]
    lo, hi = (as_tensor(v) for v in x_range)
    period = torch.broadcast_to(hi - lo, wraps.shape)[wraps]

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


def check_same_domain(
    f1: RBFMixture, f2: RBFMixture
) -> tuple[XRange, tuple[bool, ...] | None]:
    if (f1.x_range, f1.periodic) != (f2.x_range, f2.periodic):
        raise ValueError(
            f"functions on different domains: {f1.x_range, f1.periodic} and {f2.x_range, f2.periodic}"
        )
    return f1.x_range, f1.periodic


def inner(
    f1: RBFMixture["*b m1 d"],
    f2: RBFMixture["*b m2 d"],
    l0: Float[Tensor, "d"] | None,
) -> Float[Tensor, "*b"]:
    """Inner product in the rkhs of phi(.; l0) on the functions' box, in L2 if l0 is None.
    Batch shapes broadcast; pairs are compared in chunks so the temporaries stay bounded.
    """
    check_same_domain(f1, f2)
    batch = torch.broadcast_shapes(f1.a.shape[:-1], f2.a.shape[:-1])
    (m1, d), m2 = f1.x.shape[-2:], f2.x.shape[-2]

    shape = batch or (1,)

    def expanded(f: RBFMixture, m: int) -> tuple[Tensor, Tensor, Tensor]:
        """Views on the broadcast batch: chunks gather only their pairs."""
        return (
            f.l.expand(*shape, m, d),
            f.x.expand(*shape, m, d),
            f.a.expand(*shape, m),
        )

    first, second = expanded(f1, m1), expanded(f2, m2)
    n, size = math.prod(shape), max(1, CHUNK // (m1 * m2 * d))
    chunks = []
    for start in range(0, n, size):
        index = torch.unravel_index(torch.arange(start, min(start + size, n)), shape)
        chunks.append(
            _inner(
                *(t[index] for t in first),
                *(t[index] for t in second),
                l0,
                f1.x_range,
                f1.periodic,
            )
        )
    return torch.cat(chunks).reshape(batch)


def _inner(
    l1: Float[Tensor, "B m1 d"],
    x1: Float[Tensor, "B m1 d"],
    a1: Float[Tensor, "B m1"],
    l2: Float[Tensor, "B m2 d"],
    x2: Float[Tensor, "B m2 d"],
    a2: Float[Tensor, "B m2"],
    l0: Float[Tensor, "d"] | None,
    x_range: XRange,
    periodic: tuple[bool, ...] | None,
) -> Float[Tensor, "B"]:
    """inner on flat batches.
    RBF are analytic, so the rkhs inner product on the box is an isometry of the one on the line.
    See Steinwart, Hush, Scovel 2006, https://doi.org/10.1109/TIT.2006.881713
    The L2 inner product is scaled by 1 / sqrt(2 pi) per dimension.
    """
    TINY = utils.tiny(x1.dtype)
    lo, hi = (as_tensor(v) for v in x_range)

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
    K = torch.exp(log_scale + log_rbf(x1 - x2, ls, x_range, periodic))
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
) -> Float[Tensor, "*b n1 n2 o"]:
    """Squared distances between two sets of functions, per output, in the rkhs of ambient
    lengthscale l0 (in L2 on the box if l0 is None); f2 None compares f1 with itself."""
    same = f2 is None
    f2 = f1 if same else f2
    norm1 = inner(f1, f1, l0)
    norm2 = norm1 if same else inner(f2, f2, l0)
    cross = inner(f1.unsqueeze(-2), f2.unsqueeze(-3), l0)
    d2 = norm1.unsqueeze(-2) + norm2.unsqueeze(-3) - 2.0 * cross
    d2 = torch.nan_to_num(d2, nan=torch.inf).clamp(min=0.0)
    if same:  # floating point does not cancel exactly on the diagonal
        n = d2.shape[-2]
        d2 = torch.where(torch.eye(n, dtype=torch.bool)[..., None], 0.0, d2)
    return d2
