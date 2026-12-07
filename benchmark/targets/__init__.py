"""Benchmark targets: TARGETS maps a name to a constructor of the target.

A target is a finite functional objective to minimize over f: [-1, 1]^d -> R^k, an object with

    d: int                    # number of inputs
    k: int                    # number of outputs
    optimum: float | None     # infimum when known, for regret only
    periodic: tuple[bool, ...] | None  (optional) dimensions that wrap

    def __call__(self, f) -> Scalar:
        '''Objective value of f, evaluated as f(x).'''

For now only the gymnasium control tasks, each closed loop (policy of the observation) and open
loop (action as a function of time).
"""

from functools import partial

from .gymnasium import Ant, Pendulum, Swimmer

TARGETS = {
    "Pendulum-v1": Pendulum,
    "Pendulum-v1-open-loop": partial(Pendulum, open_loop=True),
    "Swimmer-v5": Swimmer,
    "Swimmer-v5-open-loop": partial(Swimmer, open_loop=True),
    "Ant-v5": Ant,
    "Ant-v5-open-loop": partial(Ant, open_loop=True),
}
