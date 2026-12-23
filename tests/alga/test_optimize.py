import math
from dataclasses import replace

import pytest
import torch

import alga
from alga import geometry, sampling, spaces
from alga.geometry import ARD, L2, RKHS
from alga.methods import OURS
from alga.spaces import FixedAmplitudes, FreeAtoms, Prior, Uniform
from alga.targets import TARGETS

FAST = dict(raw_samples=64, num_restarts=2)


@pytest.fixture(scope="module")
def target():
    return TARGETS["gramacylee_ridge"]()


def small(m: int = 2, **space) -> alga.methods.Method:
    return replace(OURS, space=FreeAtoms(m, **space))


def run(target, method, budget=5, n_init=4, seed=0):
    return alga.minimize(
        target, target.d, target.k, budget, method=method, n_init=n_init, seed=seed, **FAST
    )


def test_minimize_spends_the_budget_and_returns_the_best(target):
    calls = []
    result = alga.minimize(
        target,
        target.d,
        target.k,
        budget=6,
        n_init=4,
        method=small(),
        seed=0,
        **FAST,
        callback=lambda n, u, y: calls.append(n),
    )
    assert result.y.shape == (6,) and bool(torch.isfinite(result.y).all())
    assert result.f.a.shape == (6, 1, 2) and len(result.steps) == 2
    assert result.best_y == float(result.y.min())
    assert calls == list(range(1, 7))


def test_minimize_is_deterministic_in_the_seed(target):
    assert torch.equal(run(target, small(), seed=3).y, run(target, small(), seed=3).y)


def test_telling_a_history_resumes_the_run(target):
    straight = run(target, small(), budget=6)
    optimizer = alga.Optimizer(target.d, target.k, small(), n_init=4, **FAST)
    for f, y in zip(straight.f[:5], straight.y[:5]):
        optimizer.tell(f, float(y))
    torch.testing.assert_close(optimizer.ask().a, straight.f[5].a)


def test_pending_asks_are_distinct(target):
    optimizer = alga.Optimizer(target.d, target.k, small(), n_init=2, **FAST)
    for _ in range(2):
        u = optimizer.ask()
        optimizer.tell(u, float(target(u)))
    first, second = optimizer.ask(), optimizer.ask()
    assert not torch.allclose(first.x, second.x)
    optimizer.tell(second, float(target(second)))
    assert len(optimizer.y) == 3 and len(optimizer.pending) == 1


@pytest.mark.parametrize("space", [FreeAtoms(3), FixedAmplitudes(3)])
@pytest.mark.parametrize("geometry", [ARD(), RKHS(1e-3), RKHS(), L2()])
def test_every_cell_runs(target, space, geometry):
    method = replace(OURS, space=space, draw=Uniform(), geometry=geometry)
    result = run(target, method)
    assert bool(torch.isfinite(result.y).all()) and result.f.l.shape == (5, 1, 3, 1)
    if isinstance(space, FixedAmplitudes):  # one basis: only the amplitudes move
        assert bool(torch.all(result.f.l == result.f.l[0]))
        assert bool(torch.all(result.f.x == result.f.x[0]))


@pytest.mark.parametrize("kernel", ["matern32", "rbf"])
@pytest.mark.parametrize("geometry", [ARD(), L2()])
def test_every_kernel_family_runs(target, kernel, geometry):
    result = run(target, replace(small(3), geometry=geometry, kernel=kernel))
    assert bool(torch.isfinite(result.y).all())


@pytest.mark.parametrize("draw", [Prior(), Uniform()])
def test_both_draws_give_mixtures_within_the_bounds(target, draw):
    l_range, a_range = (1e-2, 0.5), (-2.0, 2.0)
    method = replace(small(3, l_range=l_range, a_range=a_range), draw=draw)
    f = run(target, method).f
    assert f.l.shape == f.x.shape == (5, 1, 3, 1) and f.a.shape == (5, 1, 3)
    assert bool(torch.all(f.l >= l_range[0] * (1 - 1e-9)))
    assert bool(torch.all(f.l <= l_range[1] * (1 + 1e-9)))
    assert bool(torch.all((f.x >= -1.0) & (f.x <= 1.0)))
    assert bool(torch.all((f.a >= a_range[0]) & (f.a <= a_range[1])))


def test_a_single_point_l_range_shares_one_lengthscale(target):
    f = run(target, replace(small(l_range=(0.04, 0.04)), draw=Uniform())).f
    assert torch.allclose(f.l, torch.tensor(0.04, dtype=f.l.dtype))


def test_shared_l_takes_the_coverage_lengthscale(target):
    f = run(target, small(shared_l=True)).f
    l = sampling.coverage_lengthscale(2, 1, alga.Domain()).max()
    assert torch.allclose(f.l, l.to(f.l.dtype))


def test_init_draw_changes_only_the_initial_design(target):
    method = small()
    mixed = run(target, replace(method, init_draw=Uniform()), budget=4, seed=3)
    all_uniform = run(target, replace(method, draw=Uniform()), budget=4, seed=3)
    all_prior = run(target, method, budget=4, seed=3)
    assert torch.allclose(mixed.f.x, all_uniform.f.x)
    assert not torch.allclose(mixed.f.x, all_prior.f.x)


def test_fixed_basis_shapes_and_shared_lengthscale():
    basis = spaces.fixed_basis(0, d=2, k=3, m=6)
    assert basis.x.shape == basis.l.shape == (3, 6, 2) and basis.a.shape == (3, 6)
    assert torch.allclose(basis.l, basis.l.reshape(-1)[0]) and bool(
        torch.all(basis.a == 0.0)
    )
    assert bool(torch.all((basis.x >= -1.0) & (basis.x <= 1.0)))


def test_fixed_basis_takes_the_prior_coverage_lengthscale_on_its_domain():
    domain = alga.Domain(periodic=(True, False))
    basis = spaces.fixed_basis(0, d=2, k=1, m=6, domain=domain)
    wide = alga.Domain(hi=(1.0, 3.0))
    assert torch.allclose(basis.l, sampling.coverage_lengthscale(6, 2, domain))
    assert not torch.allclose(
        spaces.fixed_basis(0, d=2, k=1, m=6, domain=wide).l, basis.l
    )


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
        method=small(),
        domain=alga.Domain(0.0, 2 * math.pi, (True,)),
        **FAST,
    )
    assert math.isfinite(result.best_y)
    assert bool(torch.all((result.f.x >= 0.0) & (result.f.x <= 2 * math.pi)))


def test_compacted_distance_matches_the_dense_one():
    f1 = alga.RBFMixture.sample((5, 2, 4, 2), generator=torch.Generator().manual_seed(0))
    f2 = alga.RBFMixture.sample((3, 2, 4, 2), generator=torch.Generator().manual_seed(1))
    keep = torch.rand(f1.a.shape, generator=torch.Generator().manual_seed(2)) < 0.4
    f1 = f1.replace(a=torch.where(keep, f1.a, 0.0))
    l0 = torch.full((2,), 0.05, dtype=f1.a.dtype)
    dense = alga.rkhs.pairwise_squared_distance(l0, f1, f2)
    compact = geometry._compacted_squared_distance(l0, f1, f2)
    torch.testing.assert_close(compact, dense)


def test_pruning_zeroes_amplitudes_of_suggestions(target):
    result = run(target, replace(small(4), prune=1.0), budget=6)
    assert bool(torch.isfinite(result.y).all())
    assert bool((result.f.a[4:] == 0).any())


def test_amplitude_boxes_default_to_the_sampler_bound():
    domain = alga.Domain()
    bound = sampling.amplitude_bound(4, 2, domain)
    free = FreeAtoms(4).build(2, 1, domain, 0)
    fixed = FixedAmplitudes(4).build(2, 1, domain, 0)
    assert free.a_bounds == (-sampling.AMPLITUDE_SDS, sampling.AMPLITUDE_SDS)
    assert fixed.a_bounds == (-bound, bound)
    assert FreeAtoms(4, a_range=(-3.0, 3.0)).build(2, 1, domain, 0).a_bounds == (-3.0, 3.0)


def test_free_amplitudes_count_prior_sds_of_their_own_atom():
    space = FreeAtoms(4).build(1, 1, alga.Domain(), 0)
    z = Prior().build(space)(torch.Generator().manual_seed(0), 512)
    f = space.to_function(z)
    torch.testing.assert_close(space.from_function(f), z)
    scale = sampling.amplitude_scale(f.l, 4, space.domain)
    torch.testing.assert_close(f.a, z[:, -4:].reshape(f.a.shape) * scale)
    # a fixed raw box would clip narrow atoms or leave wide ones unbounded
    assert 0.8 < float(z[:, -4:].std()) < 1.2


def test_padding_widens_only_the_bounded_centre_box():
    domain = alga.Domain(-1.0, 1.0, periodic=(True, False))
    plain = FreeAtoms(3).build(2, 1, domain, 0)
    padded = FreeAtoms(3, pad=True).build(2, 1, domain, 0)
    spill = 2 * math.sqrt(plain.l_bounds[1])
    x = slice(plain.n_l, plain.n_l + 6)
    dtype = plain.lo.dtype
    assert torch.allclose(padded.lo[x] - plain.lo[x], torch.tensor([0.0, -spill] * 3, dtype=dtype))
    assert torch.allclose(padded.hi[x] - plain.hi[x], torch.tensor([0.0, spill] * 3, dtype=dtype))
