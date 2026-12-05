from dataclasses import dataclass
from functools import partial
from typing import Callable

from benchmark.targets import Projection, Ridge, TestFunction
from benchmark.targets import physics
from vlse import Ackley, GramacyLee, Hartmann3, Michalewicz, Rosenbrock


@dataclass(frozen=True)
class Problem:
    """What a method may know about a target, besides calling the oracle."""

    name: str
    d: int  # input dimension of the candidate functions
    k: int  # output dimension of the candidate functions
    x_range: tuple[float, float]  # input box, the same on every dimension
    periodic: tuple[bool, ...] | None  # dimensions that wrap with period hi - lo
    budget: int  # total evaluations, initial design included
    n_init: int  # size of the initial design
    optimum: float | None  # known infimum, for regret only: methods must not use it


def _gym_targets() -> dict[str, Callable[[], TestFunction]]:
    # gymnasium is an experiments-group dependency, keep the synthetic suite importable without it
    try:
        from benchmark.targets import gymnasium
    except ImportError:
        return {}
    closed = dict(gymnasium.ENVS)
    opened = {f"{e}-open-loop": partial(c, open_loop=True) for e, c in gymnasium.ENVS.items()}
    return {**closed, **opened}


TARGETS: dict[str, Callable[[], TestFunction]] = dict(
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
    # classical optics and shape optimisation, see targets/physics/README_classical.md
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
    **_gym_targets(),
)


def make_problem(name: str, budget: int, n_init: int) -> tuple[Problem, TestFunction]:
    """Instantiate a target and describe it as a Problem."""
    target = TARGETS[name]()
    problem = Problem(
        name=name,
        d=target.d,
        k=target.k,
        x_range=(-1.0, 1.0),  # every target acts on [-1, 1]^d
        periodic=getattr(target, "periodic", None),
        budget=budget,
        n_init=n_init,
        optimum=getattr(target, "optimum", None),
    )
    return problem, target
