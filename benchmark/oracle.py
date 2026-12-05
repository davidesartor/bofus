import time
from typing import Any

import jax
import numpy as np

from benchmark.targets import TestFunction

from .problem import Problem


class BudgetExhausted(Exception):
    """Raised by the oracle once the evaluation budget is spent."""


class Oracle:
    """Evaluate candidate functions on a target, recording values, times and candidates."""

    def __init__(self, problem: Problem, target: TestFunction):
        self.problem = problem
        self.target = target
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
        return self.problem.budget - self.n

    @property
    def best(self) -> float:
        return float(np.nanmin(self.ys)) if self.ys else float("inf")

    def __call__(self, u) -> float:
        if self.remaining <= 0:
            raise BudgetExhausted
        tic = time.perf_counter()
        y = float(self.target(u, x_range=self.problem.x_range, periodic=self.problem.periodic))
        toc = time.perf_counter()
        self.ys.append(y)
        self.eval_times.append(toc - tic)
        self.wall_times.append(toc - self._start)
        self.candidates.append(jax.tree.map(np.asarray, u))
        return y
