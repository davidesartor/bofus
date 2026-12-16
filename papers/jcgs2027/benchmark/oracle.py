import time
from typing import Any, Callable

import numpy as np

X_RANGE = (-1.0, 1.0)  # every target acts on [-1, 1]^d


def detached(u: Any) -> Any:
    """u without its autograd graph, when it has one (e.g. alga.rkhs.RBFMixture)."""
    return u.detach() if hasattr(u, "detach") else u


class BudgetExhausted(Exception):
    """Raised by the oracle once the evaluation budget is spent."""


class Oracle:
    """Evaluate candidate functions on a target, recording values, times and candidates.

    What a method may know about the target: d, k, periodic (dimensions that wrap with
    period X_RANGE[1] - X_RANGE[0], or None), budget and n_init. Not the optimum.

    Runs resume and extend: an oracle built from a saved run's state() replays it. Its first
    evaluations return the recorded values (and times) without calling the target, and
    cached(name, compute) returns the recorded results of a method's expensive deterministic
    steps (e.g. each acquisition optimization) instead of computing them again. A method
    that draws its randomness outside cached steps then retraces the saved run exactly and
    goes on live from where it stopped.
    """

    def __init__(
        self,
        target,
        budget: int,
        n_init: int,
        history: dict | None = None,
        checkpoint: Callable[[], None] | None = None,
        checkpoint_every: float = 300.0,
    ):
        """history: a saved run's state() to replay; checkpoint: called after a live evaluation
        at most every checkpoint_every seconds (benchmark/run.py saves the run)."""
        self._target = target
        self.d: int = target.d  # input dimension of the candidate functions
        self.k: int = target.k  # output dimension of the candidate functions
        self.periodic: tuple[bool, ...] | None = getattr(target, "periodic", None)
        self.budget = budget  # total evaluations, initial design included
        self.n_init = n_init  # size of the initial design
        self.ys: list[float] = []
        self.eval_times: list[float] = []  # seconds spent inside the target
        self.wall_times: list[float] = []  # seconds since the oracle was created
        self.candidates: list[Any] = []  # the evaluated candidates, detached
        self.checkpoint, self.checkpoint_every = checkpoint, checkpoint_every
        history = history or {}
        self._replay = {key: list(history.get(key, [])) for key in ("y", "eval_time", "wall_time")}
        self._memo: dict[str, list] = {name: list(v) for name, v in history.get("memo", {}).items()}
        self._memo_used: dict[str, int] = {}
        # one entry per launch of the run (benchmark/run.py: machine, versions, first evaluation)
        self.segments: list[dict] = list(history.get("segments", []))
        # per-step diagnostics a method chooses to log, replayed steps included (see log)
        self.diagnostics: dict[str, list] = {}
        # live wall times continue the saved run's clock
        self._offset = self._replay["wall_time"][-1] if self._replay["wall_time"] else 0.0
        self._start = time.perf_counter()
        self._last_checkpoint = self._start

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
    def n_replay(self) -> int:
        """Evaluations replayed from the saved run before going live."""
        return len(self._replay["y"])

    @property
    def replaying(self) -> bool:
        return self.n < len(self._replay["y"])

    def __call__(self, u) -> float:
        if self.remaining <= 0:
            raise BudgetExhausted
        if self.replaying:
            i = self.n
            y = float(self._replay["y"][i])
            self.eval_times.append(float(self._replay["eval_time"][i]))
            self.wall_times.append(float(self._replay["wall_time"][i]))
            self.ys.append(y)
            self.candidates.append(detached(u))
            if not self.replaying:  # the clock restarts after the last replayed evaluation
                self._start = time.perf_counter()
            return y
        tic = time.perf_counter()
        y = float(self._target(u))
        toc = time.perf_counter()
        self.ys.append(y)
        self.eval_times.append(toc - tic)
        self.wall_times.append(self._offset + toc - self._start)
        self.candidates.append(detached(u))
        if self.checkpoint is not None and toc - self._last_checkpoint > self.checkpoint_every:
            self.checkpoint()
            self._last_checkpoint = time.perf_counter()
        return y

    def cached(self, name: str, compute: Callable[[], Any]) -> Any:
        """The next recorded result of the step called name, else compute() (recorded, so it
        must pickle)."""
        i = self._memo_used.get(name, 0)
        self._memo_used[name] = i + 1
        records = self._memo.setdefault(name, [])
        if i < len(records):
            return records[i]
        value = compute()
        records.append(value)
        return value

    def log(self, **values) -> None:
        """Record one step's diagnostics, e.g. oracle.log(log_ei=..., noise=...)."""
        for name, value in values.items():
            self.diagnostics.setdefault(name, []).append(np.asarray(value))

    @property
    def best_index(self) -> int | None:
        finite = np.isfinite(self.ys)
        return int(np.argmin(np.where(finite, self.ys, np.inf))) if finite.any() else None

    def state(self) -> dict:
        """Everything a later oracle needs to replay this run (see history)."""
        return dict(
            y=list(self.ys),
            eval_time=list(self.eval_times),
            wall_time=list(self.wall_times),
            # steps computed but never evaluated (the budget ran out) are kept too
            memo={name: list(v) for name, v in self._memo.items()},
            segments=list(self.segments),
        )
