"""Functional Bayesian optimization: minimize a black-box functional over RBF mixtures.

Optimizer is off-the-shelf BoTorch (gp.py, acquisition.py) on the parameter box of a method's
space (methods.py), as ask/tell; minimize runs it on an objective.
"""

import time
from typing import Any, Callable, NamedTuple

import numpy as np
import torch
from botorch.models import SingleTaskGP
from jaxtyping import Float
from torch import Tensor

from . import acquisition, gp, rkhs, utils
from .methods import OURS, Method
from .utils import DTYPE

# objective(u) -> scalar to minimize, where u(x) evaluates the candidate function (an
# rkhs.RBFMixture on its domain) at points x of shape (..., d)
Objective = Callable[[rkhs.RBFMixture], Any]


class Result(NamedTuple):
    """Every told function and value, the best of them, and what each suggestion found."""

    f: rkhs.RBFMixture["n k m d"]  # told functions
    y: Float[Tensor, "n"]  # objective values
    best_f: rkhs.RBFMixture["k m d"]
    best_y: float
    steps: list[acquisition.Step]  # one per suggestion this optimizer computed


class Optimizer:
    """Ask/tell BO: ask() the next function to evaluate, tell(f, y) its value.

    The first n_init asks are the initial design (method.init_draw from (seed, 2)), then BO
    suggestions, the i-th after the design reseeding BoTorch from (seed, 3, i). Functions asked
    but not told are pending: the next suggestion integrates over their outcomes (qLogEI).
    Telling a recorded history to a fresh optimizer resumes a run.
    """

    def __init__(
        self,
        d: int,
        k: int,
        method: Method = OURS,
        domain: rkhs.Domain = rkhs.Domain(),
        *,
        n_init: int = 8,
        raw_samples: int = 512,
        num_restarts: int = 10,
        seed: int = 0,
    ):
        self.method, self.n_init, self.seed = method, n_init, seed
        self.raw_samples, self.num_restarts = raw_samples, num_restarts
        self.space = method.space.build(d, k, domain, seed)
        self.draw = method.draw.build(self.space)
        init_spec = method.draw if method.init_draw is None else method.init_draw
        self.design = init_spec.build(self.space)(utils.seeded(seed, 2), n_init)
        self.features = method.geometry.build(self.space, self.draw, seed)
        self.lo, self.hi = self.space.lo, self.space.hi
        self.Z = torch.empty(0, len(self.lo), dtype=DTYPE)
        self.y: list[float] = []
        self.pending: list[tuple[rkhs.RBFMixture, Tensor]] = []
        self.steps: list[acquisition.Step] = []

    def ask(self) -> rkhs.RBFMixture["k m d"]:
        n = len(self.y) + len(self.pending)
        z = self.design[n] if n < self.n_init else self._suggest(n - self.n_init)
        f = self.space.to_function(z)
        self.pending.append((f, z))
        return f

    def tell(self, f: rkhs.RBFMixture["k m d"], y: float) -> None:
        """Record y = objective(f); f may be any function of the space, asked or not."""
        asked = [i for i, (g, _) in enumerate(self.pending) if g is f]
        if asked:
            _, z = self.pending.pop(asked[0])
        else:
            z = self.space.from_function(f[None])[0]
        self.Z = torch.cat([self.Z, z[None]])
        self.y.append(float(y))

    def result(self) -> Result:
        fs = self.space.to_function(self.Z)
        y = torch.tensor(self.y, dtype=DTYPE)
        best = int(torch.argmin(torch.where(torch.isfinite(y), y, torch.inf)))
        return Result(fs, y, fs[best], float(y[best]), self.steps)

    def _to_unit(self, z: Float[Tensor, "... p"]) -> Float[Tensor, "... p"]:
        return (z - self.lo) / (self.hi - self.lo)

    def _suggest(self, step: int) -> Float[Tensor, "p"]:
        """One BO step, BoTorch's global torch RNG reseeded from (seed, 3, step) and restored."""
        features, n_features = (None, None) if self.features is None else self.features
        pending = [z for _, z in self.pending]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(utils.seeded(self.seed, 3, step).initial_seed()))
            y = torch.tensor(self.y, dtype=DTYPE)
            tic = time.perf_counter()
            model = gp.fit(
                self._to_unit(self.Z), y, features, n_features, self.method.kernel
            )
            fitted = time.perf_counter()
            best_f = float(torch.max(-y[torch.isfinite(y)]))
            u, info = acquisition.suggest(
                model,
                best_f,
                lambda n: self._to_unit(self.draw(None, n)),
                self.raw_samples,
                self.num_restarts,
                self._to_unit(torch.stack(pending)) if pending else None,
                n_around_best=self.raw_samples if self.method.around_best else 0,
            )
            z = self.lo + u * (self.hi - self.lo)
            if self.method.prune is not None:
                z = self._prune(model, best_f, u, z)
            info = info._replace(fit_time=fitted - tic, acquisition_time=time.perf_counter() - fitted)
        self.steps.append(info)
        return z

    def _prune(
        self,
        model: SingleTaskGP,
        best_f: float,
        u: Float[Tensor, "p"],
        z: Float[Tensor, "p"],
    ) -> Float[Tensor, "p"]:
        """z with the amplitudes EI can spare (the last k m entries) at exactly zero."""
        p = len(self.lo)
        amplitudes = torch.arange(p - self.space.to_function(self.lo).a.numel(), p)
        zero = self._to_unit(torch.zeros_like(self.lo))[amplitudes]
        u, resets = acquisition.prune(
            model, best_f, u, self._to_unit(self.Z), amplitudes, zero, self.method.prune
        )
        z = self.lo + u * (self.hi - self.lo)
        z[amplitudes[resets]] = 0.0  # exact zeros let the distances drop those atoms
        return z


def minimize(
    objective: Objective,
    d: int,
    k: int,
    budget: int,
    *,
    method: Method = OURS,
    domain: rkhs.Domain = rkhs.Domain(),
    n_init: int = 8,
    raw_samples: int = 512,
    num_restarts: int = 10,
    seed: int = 0,
    callback: Callable[[int, rkhs.RBFMixture, float], None] | None = None,
    verbose: bool = False,
) -> Result:
    """Minimize objective over functions u: domain -> R^k with budget evaluations, by default
    with ours (methods.OURS). callback(n, u, y) runs after every evaluation, n done."""
    optimizer = Optimizer(
        d,
        k,
        method,
        domain,
        n_init=n_init,
        raw_samples=raw_samples,
        num_restarts=num_restarts,
        seed=seed,
    )
    for n in range(1, budget + 1):
        u = optimizer.ask()
        y = float(objective(u))
        optimizer.tell(u, y)
        if callback is not None:
            callback(n, u, y)
        if verbose:
            best = min(v if np.isfinite(v) else np.inf for v in optimizer.y)
            print(f"Evaluation {n}: current = {y:.6g}, best = {best:.6g}")
    return optimizer.result()
