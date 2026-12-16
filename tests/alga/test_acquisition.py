import math

import torch

from alga import gp
from alga.acquisition import suggest


def test_suggest_stays_in_the_cube_and_is_not_an_observed_point():
    generator = torch.Generator().manual_seed(0)
    U = torch.rand(8, 2, generator=generator)
    y = torch.sum((U - torch.tensor([0.6, 0.55])) ** 2, dim=-1)
    y = torch.cat([y, torch.full((3,), torch.nan)])  # failed evaluations are ignored
    U = torch.cat([U, U[:3]])
    model = gp.fit(U, y)
    best_f = float(torch.max(-y[torch.isfinite(y)]))

    torch.manual_seed(1)
    u, step = suggest(
        model, best_f, lambda n: torch.rand(n, 2), raw_samples=128, num_restarts=4
    )
    assert u.shape == (2,) and bool(torch.all((u >= 0) & (u <= 1)))
    assert 0 <= step.moved <= 4 and math.isfinite(step.log_ei)
    assert step.hyper.ls.shape == (2,)
    assert float(torch.min(torch.sum((U - u) ** 2, dim=-1))) > 1e-8
