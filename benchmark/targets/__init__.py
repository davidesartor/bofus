"""Benchmark targets: TARGETS maps a name to a constructor of the target.

A target is a finite functional objective to minimize over f: [-1, 1]^d -> R^k, an object with

    d: int                    # number of inputs
    k: int                    # number of outputs
    optimum: float | None     # infimum when known, for regret only
    periodic: tuple[bool, ...] | None  (optional) dimensions that wrap

    def __call__(self, f, **f_kwargs) -> Scalar:
        '''Objective value of f, evaluated as f(x, **f_kwargs).'''
"""

from functools import partial

from vlse import Ackley, GramacyLee, Hartmann3, Michalewicz, Rosenbrock

from . import physics
from .projection import Projection
from .ridge import Ridge

TARGETS = dict(
    gramacylee_ridge=partial(Ridge, GramacyLee(normalized=True)),
    ackley_ridge=partial(Ridge, Ackley(d=2, normalized=True)),
    hartmann_ridge=partial(Ridge, Hartmann3(normalized=True)),
    rosenbrock_ridge=partial(Ridge, Rosenbrock(d=4, normalized=True)),
    michalewicz_ridge=partial(Ridge, Michalewicz(d=5, normalized=True)),
    gramacylee_projection=partial(Projection, GramacyLee(normalized=True)),
    ackley_projection=partial(Projection, Ackley(d=2, normalized=True)),
    hartmann_projection=partial(Projection, Hartmann3(normalized=True)),
    rosenbrock_projection=partial(Projection, Rosenbrock(d=4, normalized=True)),
    michalewicz_projection=partial(Projection, Michalewicz(d=5, normalized=True)),
    brachistochrone=physics.Brachistochrone,
    newton_radial=physics.NewtonRadial,
    newton_2d=physics.Newton2D,
    quantum_double_well=physics.DoubleWell,
    quantum_mathieu_ring=physics.MathieuRing,
    quantum_triple_well=physics.TripleWell,
    quantum_oscillator3d=physics.CoupledOscillator,
    qubit_transfer=physics.QubitTransfer,
    qubit_x_gate=physics.QubitGate,
    transmon_x_gate=physics.TransmonGate,
    # classical optics and shape optimisation, see physics/README_classical.md
    lens_luneburg=partial(physics.GRINLens, "plane"),
    lens_fisheye=partial(physics.GRINLens, "rim"),
    drum_lambda1=partial(physics.Drum, 1),
    drum_lambda2=partial(physics.Drum, 2),
    chain_catenary=physics.HangingChain,
    soapfilm_catenoid=partial(physics.SoapFilm, 0.4),
    soapfilm_goldschmidt=partial(physics.SoapFilm, 0.6),
    grating_triplicator=partial(physics.PhaseGrating, d=1, M=3),
    grating_spots3x3=partial(physics.PhaseGrating, d=2, M=3),
    poisson_control=physics.PoissonControl,
    topology_mbb=physics.Topology,
    column_pinned=partial(physics.Column, "pinned"),
    column_clamped=partial(physics.Column, "clamped"),
    goddard=physics.Goddard,
    orbit_transfer=physics.OrbitTransfer,
)

# gymnasium is an experiments-group dependency, keep the other targets importable without it
try:
    from . import gymnasium
except ImportError:
    pass
else:
    for _env, _make in gymnasium.ENVS.items():
        TARGETS[_env] = _make
        TARGETS[f"{_env}-open-loop"] = partial(_make, open_loop=True)
