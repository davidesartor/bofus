"""Analytic LogEI maximized as BoTorch's optimize_acqf, from raw samples the caller draws
(e.g. from the function-space prior instead of uniformly in the unit cube)."""

from typing import Callable, NamedTuple

import torch
from botorch.acquisition import LogExpectedImprovement
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.optim.initializers import initialize_q_batch
from jaxtyping import Float
from torch import Tensor

from .gp import Hyper, hyper


class Step(NamedTuple):
    """What one suggestion found, for diagnostics."""

    log_ei: float  # LogEI at the suggestion
    moved: int  # restarts the optimizer moved from their start (flat LogEI: none)
    hyper: Hyper


def suggest(
    model: SingleTaskGP,
    best_f: float,
    draw: Callable[[int], Float[Tensor, "n p"]],
    raw_samples: int = 512,
    num_restarts: int = 10,
) -> tuple[Float[Tensor, "p"], Step]:
    """Maximize LogEI over best_f on the unit cube, as optimize_acqf from raw_samples starts
    draw(raw_samples) and num_restarts of them picked by initialize_q_batch (Boltzmann, eta 1).
    """
    acq = LogExpectedImprovement(model, best_f=best_f)
    raw = draw(raw_samples)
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
    )
    best = int(torch.argmax(values))
    moved = int(torch.any(candidates != starts, dim=(-2, -1)).sum())
    return candidates[best, 0].detach(), Step(float(values[best]), moved, hyper(model))
