import time
from typing import Any

import jax
import numpy as np

X_RANGE = (-1.0, 1.0)  # every target acts on [-1, 1]^d


class BudgetExhausted(Exception):
    """Raised by the oracle once the evaluation budget is spent."""


class Oracle:
    """Evaluate candidate functions on a target, recording values, times and candidates.

    What a method may know about the target: d, k, periodic (dimensions that wrap with
    period X_RANGE[1] - X_RANGE[0], or None), budget and n_init. Not the optimum.
    """

    def __init__(self, target, budget: int, n_init: int):
        self._target = target
        self.d: int = target.d  # input dimension of the candidate functions
        self.k: int = target.k  # output dimension of the candidate functions
        self.periodic: tuple[bool, ...] | None = getattr(target, "periodic", None)
        self.budget = budget  # total evaluations, initial design included
        self.n_init = n_init  # size of the initial design
        self.ys: list[float] = []
        self.eval_times: list[float] = []  # seconds spent inside the target
        self.wall_times: list[float] = []  # seconds since the oracle was created
        self.candidates: list[Any] = []  # the evaluated pytrees, moved to host
        self._start = time.perf_counter()

    @property
    def n(self) -> int:
        return len(self.ys)

    @property
    def remaining(self) -> int:
        return self.budget - self.n

    @property
    def best(self) -> float:
        return float(np.nanmin(self.ys)) if self.ys else float("inf")

    def __call__(self, u) -> float:
        if self.remaining <= 0:
            raise BudgetExhausted
        tic = time.perf_counter()
        y = float(self._target(u, x_range=X_RANGE, periodic=self.periodic))
        toc = time.perf_counter()
        self.ys.append(y)
        self.eval_times.append(toc - tic)
        self.wall_times.append(toc - self._start)
        self.candidates.append(jax.tree.map(np.asarray, u))
        return y
