"""Problem-agnostic method specs: a Method is the space searched, its draw and the GP geometry.
Optimizer materializes them on a problem (d, k, domain, seed); ablations are
dataclasses.replace(OURS, ...)."""

from dataclasses import dataclass
from typing import Optional, Protocol

from . import gp, rkhs, sampling, spaces


@dataclass(frozen=True)
class FreeAtoms:
    """m free atoms per output (log l, x, a); shared_l fixes every squared lengthscale at the
    sampler's coverage lengthscale for m atoms. a_range None bounds each amplitude in prior sds
    of its own atom (spaces.AtomSpace), else raw amplitudes;
    pad lets centres leave bounded dims by 2 sqrt(l_max)."""

    m: int = 8
    l_range: rkhs.LRange | tuple[None, None] = (None, None)  # as rkhs.default_l_range
    a_range: Optional[tuple[float, float]] = None
    pad: bool = False
    shared_l: bool = False

    def build(self, d: int, k: int, domain: rkhs.Domain, seed: int) -> spaces.AtomSpace:
        l_range = self.l_range
        if self.shared_l:
            l = float(sampling.coverage_lengthscale(self.m, d, domain).max())
            l_range = (l, l)
        return spaces.AtomSpace(d, k, self.m, domain, l_range, self.a_range, self.pad)


@dataclass(frozen=True)
class FixedAmplitudes:
    """The amplitudes of m atoms per output of a fixed basis (spaces.fixed_basis, from seed)."""

    m: int = 16
    a_range: Optional[tuple[float, float]] = None

    def build(self, d: int, k: int, domain: rkhs.Domain, seed: int) -> spaces.AmplitudeSpace:
        basis = spaces.fixed_basis(seed, d, k, self.m, domain)
        return spaces.AmplitudeSpace(basis, self.a_range)


@dataclass(frozen=True)
class Prior:
    """Free atoms from the function-space sampler at the given coverage."""

    coverage: float = 1.0

    def build(self, space: spaces.AtomSpace) -> spaces.Draw:
        return spaces.prior_draw(space, self.coverage)


@dataclass(frozen=True)
class Uniform:
    """Parameter vectors uniform in the space's box."""

    def build(self, space: spaces.Space) -> spaces.Draw:
        return spaces.uniform_draw(space)


class DrawSpec(Protocol):
    def build(self, space: spaces.Space) -> spaces.Draw: ...


@dataclass(frozen=True)
class RKHS:
    """Distances in the ambient RKHS at squared lengthscale l0 (default the space's smallest)."""

    l0: Optional[float] = None

    def build(self, space: spaces.Space, draw: spaces.Draw, seed: int) -> spaces.Features:
        l0 = space.l_min if self.l0 is None else self.l0
        return spaces.distance_features(space, draw, seed, l0)


@dataclass(frozen=True)
class L2:
    """Distances in L2 on the box."""

    def build(self, space: spaces.Space, draw: spaces.Draw, seed: int) -> spaces.Features:
        return spaces.distance_features(space, draw, seed, None)


@dataclass(frozen=True)
class ARD:
    """BoTorch's ARD kernel on the parameters."""

    def build(self, space: spaces.Space, draw: spaces.Draw, seed: int) -> None:
        return None


@dataclass(frozen=True)
class Method:
    """init_draw defaults to draw; prune rho (BONSAI) zeroes the amplitudes of each suggestion
    that EI can spare (acquisition.prune), None keeps them all; around_best adds as many raw
    samples around the best points (acquisition.around_best) as draw gives, as BoTorch does;
    kernel is the GP's family on the geometry's distance (BoTorch itself ships "rbf")."""

    space: FreeAtoms | FixedAmplitudes = FreeAtoms()
    draw: DrawSpec = Prior()
    geometry: RKHS | L2 | ARD = L2()
    init_draw: Optional[DrawSpec] = None
    prune: float | None = 0.2
    around_best: bool = True
    kernel: gp.Family = "matern52"


# free atoms from the prior compared in L2 on the box, BONSAI-pruned,
# half the raw samples around the best points
OURS = Method()
