import math

import pytest
import torch

import alga
from tests.ridge import RIDGES

FAST = dict(raw_samples=64, num_restarts=2)


@pytest.fixture(scope="module")
def target():
    return RIDGES["gramacylee_ridge"]()


def test_minimize_spends_the_budget_and_returns_the_best(target):
    calls = []
    result = alga.minimize(
        target,
        target.d,
        target.k,
        budget=6,
        n_init=4,
        m=2,
        seed=0,
        **FAST,
        callback=lambda n, u, y: calls.append(n),
    )
    assert result.y.shape == (6,) and bool(torch.isfinite(result.y).all())
    assert result.f.a.shape == (6, 1, 2) and len(result.steps) == 2
    assert result.best_y == float(result.y.min())
    assert calls == list(range(1, 7))


def test_minimize_is_deterministic_in_the_seed(target):
    run = lambda: alga.minimize(
        target, target.d, target.k, budget=5, n_init=4, m=2, seed=3, **FAST
    )  # noqa: E731
    assert torch.equal(run().y, run().y)


@pytest.mark.parametrize("representation", ["fixed", "free"])
@pytest.mark.parametrize("geometry", ["ard", "rkhs", "l2"])
def test_every_cell_runs(target, representation, geometry):
    result = alga.minimize(
        target,
        target.d,
        target.k,
        budget=5,
        n_init=4,
        m=3,
        representation=representation,
        geometry=geometry,
        **FAST,
    )
    assert bool(torch.isfinite(result.y).all()) and result.f.l.shape == (5, 1, 3, 1)
    if representation == "fixed":  # one basis: only the amplitudes move
        assert bool(torch.all(result.f.l == result.f.l[0])) and bool(
            torch.all(result.f.x == result.f.x[0])
        )


@pytest.mark.parametrize("sampler", ["prior", "uniform"])
def test_both_samplers_give_mixtures_within_the_bounds(target, sampler):
    l_range, a_range = (1e-2, 0.5), (-2.0, 2.0)
    result = alga.minimize(
        target,
        target.d,
        target.k,
        budget=5,
        n_init=4,
        m=3,
        sampler=sampler,
        l_range=l_range,
        a_range=a_range,
        **FAST,
    )
    f = result.f
    assert f.l.shape == f.x.shape == (5, 1, 3, 1) and f.a.shape == (5, 1, 3)
    assert bool(
        torch.all((f.l >= l_range[0] * (1 - 1e-9)) & (f.l <= l_range[1] * (1 + 1e-9)))
    )
    assert bool(torch.all((f.x >= -1.0) & (f.x <= 1.0)))
    assert bool(torch.all((f.a >= a_range[0]) & (f.a <= a_range[1])))
    assert bool(torch.isfinite(result.y).all())


def test_fixed_l_shares_one_lengthscale(target):
    for representation in ("fixed", "free"):
        result = alga.minimize(
            target,
            target.d,
            target.k,
            budget=5,
            n_init=4,
            m=2,
            fixed_l=0.04,
            representation=representation,
            **FAST,
        )
        assert torch.allclose(result.f.l, torch.tensor(0.04, dtype=result.f.l.dtype))


def test_fixed_l_prior_is_the_fixed_basis_lengthscale(target):
    free = alga.minimize(
        target, target.d, target.k, budget=4, n_init=4, m=4, fixed_l="prior"
    )
    fixed = alga.minimize(
        target, target.d, target.k, budget=4, n_init=4, m=4, representation="fixed"
    )
    assert torch.allclose(free.f.l, fixed.f.l[0, 0, 0, 0])


def test_init_sampler_changes_only_the_initial_design(target):
    common = dict(budget=4, n_init=4, m=2, seed=3)
    prior = alga.minimize(target, target.d, target.k, **common)
    mixed = alga.minimize(
        target, target.d, target.k, sampler="prior", init_sampler="uniform", **common
    )
    uniform = alga.minimize(target, target.d, target.k, sampler="uniform", **common)
    assert torch.allclose(mixed.f.x, uniform.f.x) and not torch.allclose(
        mixed.f.x, prior.f.x
    )


def test_include_zero_starts_from_the_zero_function(target):
    result = alga.minimize(
        target, target.d, target.k, budget=4, n_init=4, m=2, include_zero=True
    )
    assert bool(torch.all(result.f.a[0] == 0.0))


def test_fixed_basis_shapes_and_shared_lengthscale():
    basis = alga.fixed_basis(0, d=2, k=3, m=6)
    assert basis.x.shape == basis.l.shape == (3, 6, 2) and basis.a.shape == (3, 6)
    assert torch.allclose(basis.l, basis.l.reshape(-1)[0]) and bool(
        torch.all(basis.a == 0.0)
    )
    assert bool(torch.all((basis.x >= -1.0) & (basis.x <= 1.0)))


def test_minimize_accepts_a_user_objective_on_another_box():
    # a user objective: squared distance to sin on [0, 2 pi], checked on a grid
    xs = torch.linspace(0.0, 2 * math.pi, 64, dtype=torch.float64)[:, None]

    def objective(u):
        return torch.mean((u(xs)[:, 0] - torch.sin(xs[:, 0])) ** 2)

    result = alga.minimize(
        objective,
        1,
        1,
        budget=5,
        n_init=4,
        m=2,
        x_range=(0.0, 2 * math.pi),
        periodic=(True,),
        **FAST,
    )
    assert math.isfinite(result.best_y)
    assert bool(torch.all((result.f.x >= 0.0) & (result.f.x <= 2 * math.pi)))
