"""LogEI maximized as BoTorch's optimize_acqf, from raw samples the caller draws (e.g.
from the function-space prior instead of uniformly in the unit cube) and from steps around the
best points in the kernel's pullback metric; MC qLogEI given pending points."""

import math

from typing import Callable, NamedTuple

import torch
from botorch.acquisition import LogExpectedImprovement, qLogExpectedImprovement
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.optim.initializers import initialize_q_batch
from jaxtyping import Bool, Float, Int
from torch import Tensor

from . import utils
from .gp import Hyper, hyper, pullback_metric


class Step(NamedTuple):
    """What one suggestion found, for diagnostics."""

    log_ei: float  # LogEI at the suggestion (joint MC qLogEI with pending points)
    moved: int  # restarts the optimizer moved from their start (flat LogEI: none)
    hyper: Hyper
    fit_time: float = float("nan")  # seconds fitting the GP (set by the caller)
    acquisition_time: float = float("nan")  # seconds maximizing LogEI, pruning included


def around_best(
    model: SingleTaskGP,
    n: int,
    best_pct: float = 5.0,
    step_range: tuple[float, float] = (1e-2, 0.3),
) -> Float[Tensor, "n p"]:
    """n points around the top best_pct% training inputs by posterior mean (BoTorch's
    sample_around_best centres), in turn: Gaussian
    steps of r ~ LogUniform(step_range) kernel lengthscales in the pullback metric G, clipped to
    the unit cube. Directions G does not see (e.g. pruned atoms) stay put."""
    U = model.train_inputs[0]
    with torch.no_grad():
        mean = model.posterior(U).mean.squeeze(-1)
    n_best = max(1, round(best_pct / 100 * len(U)))
    best = U[torch.topk(mean, n_best).indices]
    centre = torch.arange(n) % len(best)
    steps = torch.zeros(n, U.shape[-1], dtype=U.dtype)
    for c, u0 in enumerate(best):
        w, V = torch.linalg.eigh(pullback_metric(model, u0))
        seen = w > math.sqrt(utils.eps(U.dtype)) * w.max()
        rows = centre == c
        if not seen.any():  # G = 0: no direction the kernel sees, the centre stays put
            continue
        g = torch.randn(int(rows.sum()), int(seen.sum()), dtype=U.dtype)
        # E[du^T G du] = 1: unit steps in kernel lengthscales
        steps[rows] = (g / torch.sqrt(w[seen])) @ V[:, seen].T / math.sqrt(int(seen.sum()))
    lo, hi = (math.log(v) for v in step_range)
    r = torch.exp(lo + (hi - lo) * torch.rand(n, 1, dtype=U.dtype))
    return torch.clamp(best[centre] + r * steps, 0.0, 1.0)


def suggest(
    model: SingleTaskGP,
    best_f: float,
    draw: Callable[[int], Float[Tensor, "n p"]],
    raw_samples: int = 512,
    num_restarts: int = 10,
    pending: Float[Tensor, "r p"] | None = None,
    maxiter: int = 200,
    n_around_best: int = 0,
) -> tuple[Float[Tensor, "p"], Step]:
    """Maximize LogEI over best_f on the unit cube, as optimize_acqf from raw_samples starts
    (draw(raw_samples) plus n_around_best around_best, as BoTorch's sample_around_best) and num_restarts of them picked by
    initialize_q_batch (Boltzmann, eta 1).
    pending: points under evaluation; MC qLogEI then integrates over their outcomes.
    maxiter: L-BFGS-B cap; uncapped runs ~8x longer for a LogEI ~0.02-0.06 higher.
    """
    if pending is None or len(pending) == 0:
        acq = LogExpectedImprovement(model, best_f=best_f)
    else:
        acq = qLogExpectedImprovement(model, best_f=best_f, X_pending=pending)
    raw = draw(raw_samples)
    if n_around_best > 0:
        raw = torch.cat([raw, around_best(model, n_around_best)])
    with torch.no_grad():
        scores = torch.cat([acq(batch[:, None, :]) for batch in raw.split(64)])
    starts, _ = initialize_q_batch(raw[:, None, :], scores, n=num_restarts, eta=1.0)
    p = raw.shape[-1]
    bounds = torch.stack(
        [torch.zeros(p, dtype=raw.dtype), torch.ones(p, dtype=raw.dtype)]
    )
    candidates, values = optimize_acqf(
        acq,
        bounds,
        q=1,
        num_restarts=num_restarts,
        batch_initial_conditions=starts,
        return_best_only=False,
        options={"maxiter": maxiter},
    )
    best = int(torch.argmax(values))
    moved = int(torch.any(candidates != starts, dim=(-2, -1)).sum())
    return candidates[best, 0].detach(), Step(float(values[best]), moved, hyper(model))


def prune(
    model: SingleTaskGP,
    best_f: float,
    candidate: Float[Tensor, "p"],
    observed: Float[Tensor, "n p"],
    coords: Int[Tensor, "g"],
    default: Float[Tensor, "g"],
    rho: float,
) -> tuple[Float[Tensor, "p"], Bool[Tensor, "g"]]:
    """BONSAI (Daulton et al. 2026): greedily reset candidate[coords] to default while EI
    keeps 1 - rho of its gain over the best observed design; returns the point and the resets.
    """
    acq = LogExpectedImprovement(model, best_f=best_f)

    def log_ei(points: Float[Tensor, "b p"]) -> Float[Tensor, "b"]:
        with torch.no_grad():
            return torch.cat([acq(batch[:, None, :]) for batch in points.split(64)])

    # EI(x) >= EI(x*) - rho (EI(x*) - b), b = max EI over observed designs, in log space
    log_star = log_ei(candidate[None])[0]
    log_b = torch.max(log_ei(observed))
    b_ratio = torch.exp(torch.clamp(log_b - log_star, max=0.0))
    floor = log_star + torch.log1p(-rho * (1.0 - b_ratio))

    point = candidate.clone()
    live = point[coords] != default
    while live.any():
        trials_at = torch.nonzero(live)[:, 0]
        trials = point.expand(len(trials_at), -1).clone()
        trials[torch.arange(len(trials_at)), coords[trials_at]] = default[trials_at]
        values = log_ei(trials)
        best = int(torch.argmax(values))
        if values[best] < floor:
            break
        point = trials[best]
        live[trials_at[best]] = False
    resets = (candidate[coords] != default) & ~live
    return point, resets
