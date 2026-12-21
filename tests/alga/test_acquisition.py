import math

import torch

from alga import gp
from alga.acquisition import around_best, prune, suggest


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


def test_suggest_with_a_pending_point_moves_away_from_it():
    generator = torch.Generator().manual_seed(0)
    U = torch.rand(8, 2, generator=generator)
    y = torch.sum((U - torch.tensor([0.6, 0.55])) ** 2, dim=-1)
    model = gp.fit(U, y)
    best_f = float(torch.max(-y))
    draw = lambda n: torch.rand(n, 2)  # noqa: E731

    torch.manual_seed(1)
    u, step = suggest(model, best_f, draw, raw_samples=128, num_restarts=4)
    torch.manual_seed(1)
    v, pending_step = suggest(
        model, best_f, draw, raw_samples=128, num_restarts=4, pending=u[None]
    )
    assert float(torch.sum((u - v) ** 2)) > 1e-4
    assert bool(torch.all((v >= 0) & (v <= 1)))


def test_prune_resets_the_irrelevant_coordinate_and_keeps_the_gain():
    generator = torch.Generator().manual_seed(0)
    U = torch.rand(12, 2, generator=generator)
    y = (U[:, 0] - 0.8) ** 2  # the second coordinate is irrelevant
    model = gp.fit(U, y)
    best_f = float(torch.max(-y))

    candidate = torch.tensor([0.8, 0.9])
    coords, default = torch.tensor([0, 1]), torch.tensor([0.5, 0.5])
    point, resets = prune(model, best_f, candidate, U, coords, default, rho=0.2)
    assert resets.tolist() == [False, True]
    assert point.tolist() == [0.8, 0.5]



def test_around_best_steps_a_few_kernel_lengthscales_from_the_best_points():
    generator = torch.Generator().manual_seed(0)
    U = torch.rand(12, 2, generator=generator, dtype=torch.float64)
    y = torch.sum((U - torch.tensor([0.6, 0.55], dtype=torch.float64)) ** 2, dim=-1)
    model = gp.fit(U, y)
    ls = model.covar_module.lengthscale.detach().reshape(-1)

    torch.manual_seed(1)
    points = around_best(model, 64, best_pct=25, step_range=(1e-2, 0.3))
    assert points.shape == (64, 2) and bool(torch.all((points >= 0) & (points <= 1)))
    best = U[torch.topk(-y, 3).indices]
    r = torch.sqrt(torch.sum(((points[:, None] - best) / ls) ** 2, dim=-1)).amin(-1)
    assert float(r.max()) < 1.5 and float(r.median()) > 1e-3


def test_suggest_mixes_draws_and_steps_around_best():
    generator = torch.Generator().manual_seed(0)
    U = torch.rand(8, 2, generator=generator, dtype=torch.float64)
    y = torch.sum((U - torch.tensor([0.6, 0.55], dtype=torch.float64)) ** 2, dim=-1)
    model = gp.fit(U, y)
    draw = lambda n: torch.rand(n, 2, dtype=torch.float64)  # noqa: E731
    torch.manual_seed(1)
    u, step = suggest(model, float(torch.max(-y)), draw, 64, 4, n_around_best=64)
    assert bool(torch.all((u >= 0) & (u <= 1))) and math.isfinite(step.log_ei)
