"""Problem-agnostic method specs: a Method is the space searched, its draw and the GP geometry.
Optimizer materializes them on a problem (d, k, domain, seed); ablations are
dataclasses.replace(OURS, ...)."""

from dataclasses import dataclass
from typing import Optional

from . import gp
from .geometry import ARD, L2, RKHS
from .spaces import DrawSpec, FixedAmplitudes, FreeAtoms, Prior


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
