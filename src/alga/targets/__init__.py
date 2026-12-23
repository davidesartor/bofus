"""Benchmark targets: TARGETS maps a name to a constructor of the target.

A target is a finite functional objective to minimize over f: [-1, 1]^d -> R^k, an object with

    d: int                    # number of inputs
    k: int                    # number of outputs
    optimum: float | None     # infimum when known, for regret only
    periodic: tuple[bool, ...] | None  (optional) dimensions that wrap

    def __call__(self, f) -> Scalar:
        '''Objective value of f, evaluated as f(x).'''

Synthetic ridges and projections of the five NeurIPS 2026 profiles, d = 1..5 (cheap, optimum 0),
and the gymnasium control tasks, each closed loop (policy of the observation) and open loop
(action as a function of time); these need the `targets` extra. `import alga` does not load
this module.
"""

from functools import partial

from .projection import Projection
from .ridge import Ridge, ackley, gramacy_lee, hartmann3, michalewicz, rosenbrock


def gym(name: str, **kwargs):
    """Constructor of a gymnasium target, imported on call so the rest works without the extra."""

    def make():
        from . import gymnasium

        return getattr(gymnasium, name)(**kwargs)

    return make


TARGETS = {
    "gramacylee_ridge": partial(Ridge, gramacy_lee, 1),
    "ackley_ridge": partial(Ridge, ackley, 2),
    "hartmann_ridge": partial(Ridge, hartmann3, 3),
    "rosenbrock_ridge": partial(Ridge, rosenbrock, 4),
    "michalewicz_ridge": partial(Ridge, michalewicz, 5),
    "gramacylee_projection": partial(Projection, gramacy_lee, 1),
    "ackley_projection": partial(Projection, ackley, 2),
    "hartmann_projection": partial(Projection, hartmann3, 3),
    "rosenbrock_projection": partial(Projection, rosenbrock, 4),
    "michalewicz_projection": partial(Projection, michalewicz, 5),
    "Pendulum-v1": gym("Pendulum"),
    "Pendulum-v1-open-loop": gym("Pendulum", open_loop=True),
    "Swimmer-v5": gym("Swimmer"),
    "Swimmer-v5-open-loop": gym("Swimmer", open_loop=True),
    "Ant-v5": gym("Ant"),
    "Ant-v5-open-loop": gym("Ant", open_loop=True),
}
