"""Physics benchmark targets: variational and optimal-control problems, see the READMEs."""

from .brachistochrone import Brachistochrone
from .catenary import HangingChain, SoapFilm
from .column import Column
from .drum import Drum
from .goddard import Goddard
from .grating import PhaseGrating
from .lens import GRINLens
from .newton import Newton2D, NewtonRadial
from .orbit import OrbitTransfer
from .poisson import PoissonControl
from .quantum import CoupledOscillator, DoubleWell, MathieuRing, RayleighRitz, TripleWell
from .qubit import PulseControl, QubitGate, QubitTransfer, TransmonGate
from .topology import Topology
