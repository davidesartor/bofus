from dataclasses import dataclass
from functools import partial
from typing import Callable

from targets import Projection, Ridge, TestFunction
from targets.physics import Drum, GRINLens, HangingChain, SoapFilm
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
        from targets import gymnasium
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
    # classical optics and shape optimisation, see targets/physics/README_classical.md
    lens_luneburg=partial(GRINLens, "plane"),
    lens_fisheye=partial(GRINLens, "rim"),
    drum_lambda1=partial(Drum, 1),
    drum_lambda2=partial(Drum, 2),
    chain_catenary=HangingChain,
    soapfilm_catenoid=partial(SoapFilm, 0.4),
    soapfilm_goldschmidt=partial(SoapFilm, 0.6),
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
