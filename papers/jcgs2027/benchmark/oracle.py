import time
from contextlib import contextmanager
from typing import Any, Callable

import numpy as np

from alga.rkhs import Domain

X_RANGE = (-1.0, 1.0)  # every target acts on [-1, 1]^d


def detached(u: Any) -> Any:
    """u without its autograd graph, when it has one (e.g. alga.rkhs.RBFMixture)."""
    return u.detach() if hasattr(u, "detach") else u


class Timer:
    """Seconds a method spends fitting its model and maximizing its acquisition, per step:
    `with timer("fit"): ...`, then oracle(u, **timer.pop())."""

    def __init__(self):
        self.seconds = dict(fit=0.0, acquisition=0.0)

    @contextmanager
    def __call__(self, phase: str):
        tic = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[phase] += time.perf_counter() - tic

    def pop(self) -> dict[str, float]:
        """fit_time and acquisition_time since the last pop, as oracle diagnostics."""
        seconds, self.seconds = self.seconds, dict(fit=0.0, acquisition=0.0)
        return {f"{phase}_time": t for phase, t in seconds.items()}


class BudgetExhausted(Exception):
    """Raised by the oracle once the evaluation budget is spent."""


class Oracle:
    """Evaluate candidate functions on a target, recording values, times, candidates and
    per-evaluation diagnostics.

    What a method may know about the target: d, k, periodic (dimensions that wrap with
    period X_RANGE[1] - X_RANGE[0], or None) and domain (both, as an alga.Domain), budget
    and n_init. Not the optimum.

    Runs resume: an oracle built with a saved run's history hands its evaluations to a method
    that calls resume() first (ours retells them to alga.Optimizer). A method that evaluates
    without resuming starts over, and the history is dropped.
    """

    def __init__(
        self,
        target,
        budget: int,
        n_init: int,
        history: dict | None = None,
        checkpoint: Callable[[], None] | None = None,
        checkpoint_every: float = 60.0,
        segment: dict | None = None,
    ):
        """history: a saved run (candidates, y, eval_time, wall_time, diagnostics, segments);
        checkpoint: called after a live evaluation at most every checkpoint_every seconds
        (benchmark/run.py saves the run); segment: this launch's record (machine, versions)."""
        self._target = target
        self.d: int = target.d  # input dimension of the candidate functions
        self.k: int = target.k  # output dimension of the candidate functions
        self.periodic: tuple[bool, ...] | None = getattr(target, "periodic", None)
        self.domain = Domain(*X_RANGE, self.periodic)  # the box and its wrapping dims
        self.budget = budget  # total evaluations, initial design included
        self.n_init = n_init  # size of the initial design
        self.ys: list[float] = []
        self.eval_times: list[float] = []  # seconds spent inside the target
        self.wall_times: list[float] = []  # seconds since the run started
        self.candidates: list[Any] = []  # the evaluated candidates, detached
        self.diagnostics: dict[str, list] = {}  # per evaluation, as the method passed them
        self.checkpoint, self.checkpoint_every = checkpoint, checkpoint_every
        self._history = history
        # one entry per launch of the run: first is its first live evaluation
        self.segments: list[dict] = [dict(segment or {}, first=0)]
        self._offset = 0.0
        self._start = self._last_checkpoint = time.perf_counter()

    @property
    def n(self) -> int:
        return len(self.ys)

    @property
    def remaining(self) -> int:
        return self.budget - self.n

    @property
    def best(self) -> float:
        return float(np.nanmin(self.ys)) if self.ys else float("inf")

    @property
    def best_index(self) -> int | None:
        finite = np.isfinite(self.ys)
        return int(np.argmin(np.where(finite, self.ys, np.inf))) if finite.any() else None

    def resume(self) -> list[tuple[Any, float]]:
        """The saved run's (candidate, y) pairs, recorded as this run's first evaluations."""
        history, self._history = self._history, None
        if not history:
            return []
        n = min(len(history["y"]), self.budget)
        self.ys = [float(y) for y in history["y"][:n]]
        self.eval_times = [float(t) for t in history["eval_time"][:n]]
        self.wall_times = [float(t) for t in history["wall_time"][:n]]
        self.candidates = list(history["candidates"][:n])
        self.diagnostics = {
            name: list(v[:n]) for name, v in history.get("diagnostics", {}).items()
        }
        self.segments = [*history.get("segments", []), dict(self.segments[-1], first=n)]
        # live wall times continue the saved run's clock
        self._offset = self.wall_times[-1] if n else 0.0
        self._start = time.perf_counter()
        return list(zip(self.candidates, self.ys))

    def __call__(self, u, **diagnostics) -> float:
        """y = target(u); diagnostics (e.g. log_ei=...) are recorded with this evaluation."""
        if self.remaining <= 0:
            raise BudgetExhausted
        self._history = None  # a method that did not resume starts over
        tic = time.perf_counter()
        y = float(self._target(u))
        toc = time.perf_counter()
        self.ys.append(y)
        self.eval_times.append(toc - tic)
        self.wall_times.append(self._offset + toc - self._start)
        self.candidates.append(detached(u))
        for name, value in diagnostics.items():
            self.diagnostics.setdefault(name, []).append(np.asarray(value))
        if self.checkpoint is not None and toc - self._last_checkpoint > self.checkpoint_every:
            self.checkpoint()
            self._last_checkpoint = time.perf_counter()
        return y
