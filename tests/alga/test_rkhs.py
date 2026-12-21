import pytest
import torch
from torch.testing import assert_close

from alga import rkhs

BOX = (-1.0, 1.0)
DOMAIN = rkhs.Domain(*BOX)


def gen(seed):
    return torch.Generator().manual_seed(seed)


def rbf(l, x1, x2):
    return torch.exp(-0.5 * torch.sum((x1 - x2) ** 2 / l, dim=-1))


def random_mixture(seed, k=2, m=4, d=3, l_min=0.5, x_range=BOX, periodic=None):
    g = gen(seed)
    l = torch.rand(k, m, d, generator=g) + l_min
    x = 2 * torch.rand(k, m, d, generator=g) - 1
    a = torch.randn(k, m, generator=g)
    return rkhs.RBFMixture(l, x, a, rkhs.Domain(*x_range, periodic))


def test_mixture_sums_per_point_rbf_atoms():
    """The mixture is the amplitude-weighted RBF sum with each atom's own lengthscale."""
    f = random_mixture(0)
    t = torch.rand(7, 3, generator=gen(1))
    expected = torch.einsum("km,tkm->tk", f.a, rbf(f.l, t[:, None, None, :], f.x))
    assert_close(f(t), expected)
    assert_close(f(t[0]), expected[0])


def test_ambient_inner_product_norm_is_positive():
    f = random_mixture(0, l_min=1.0)
    l0 = torch.full((3,), 0.25)  # l > l0 / 2 everywhere
    assert bool((rkhs.inner(f, f, l0) > 0.0).all())


def test_ambient_inner_product_matches_plain_rkhs_when_l_is_ambient():
    """With every lengthscale equal to the host's, the inner product is the kernel sum."""
    x1, x2 = torch.rand(1, 4, 2, generator=gen(0)), torch.rand(
        1, 3, 2, generator=gen(1)
    )
    a1, a2 = torch.ones(1, 4), torch.ones(1, 3)
    l0 = torch.full((2,), 0.7**2)
    f1 = rkhs.RBFMixture(l0.expand(x1.shape), x1, a1)
    f2 = rkhs.RBFMixture(l0.expand(x2.shape), x2, a2)

    plain = torch.einsum("ij,i,j->", rbf(l0, x1[0][:, None], x2[0][None]), a1[0], a2[0])
    assert_close(rkhs.inner(f1, f2, l0)[0], plain)


def test_ambient_inner_product_is_symmetric():
    f1, f2 = random_mixture(0), random_mixture(1)
    l0 = torch.full((3,), 0.25)
    assert_close(rkhs.inner(f1, f2, l0), rkhs.inner(f2, f1, l0))


def test_inner_product_is_inf_outside_the_ambient_rkhs():
    """An atom with l <= l0 / 2 falls outside the host space."""
    f = random_mixture(0, l_min=0.1)
    narrow = f.replace(l=torch.full_like(f.l, 0.1))
    l0 = torch.full((3,), 0.5)
    assert bool(torch.isinf(rkhs.inner(narrow, narrow, l0)).all())
    assert bool(torch.isinf(rkhs.distance(narrow, narrow, l0)).all())


def test_distance_to_itself_is_zero_with_finite_gradients():
    """Coincident functions must hit the exact-zero branch, not sqrt's cusp."""
    f = random_mixture(0)
    l0 = torch.full((3,), 0.25)
    assert rkhs.distance(f, f, l0).abs().max() < 1e-3

    leaves = [t.clone().requires_grad_() for t in (f.l, f.x, f.a)]
    g = f.replace(l=leaves[0], x=leaves[1], a=leaves[2])
    rkhs.distance(g, g, l0).sum().backward()
    assert all(bool(torch.isfinite(t.grad).all()) for t in leaves)


def test_distance_is_symmetric_and_invariant_to_atom_order():
    f1, f2 = random_mixture(0), random_mixture(1)
    l0 = torch.full((3,), 0.25)
    d12 = rkhs.distance(f1, f2, l0)
    assert_close(d12, rkhs.distance(f2, f1, l0))
    shuffled = f2.replace(l=f2.l.flip(1), x=f2.x.flip(1), a=f2.a.flip(1))
    assert_close(rkhs.distance(f1, shuffled, l0), d12)


def test_distance_matches_norm_of_pointwise_difference():
    """d(f1, f2)^2 = <f1,f1> + <f2,f2> - 2<f1,f2> by construction."""
    f1, f2 = random_mixture(0), random_mixture(1)
    for l0 in (torch.full((3,), 0.25), None):
        d2 = (
            rkhs.inner(f1, f1, l0)
            + rkhs.inner(f2, f2, l0)
            - 2.0 * rkhs.inner(f1, f2, l0)
        )
        assert_close(rkhs.distance(f1, f2, l0) ** 2, d2)


MIXED = (True, False)
STRETCHED = ((0.5, -3.0), (2.0, 1.0))


def test_periodic_inputs_wrap():
    f = random_mixture(0, k=2, m=4, d=2, l_min=0.05, periodic=MIXED)
    t = torch.rand(7, 2, generator=gen(1))
    shifted = t + torch.tensor([2.0, 0.0])
    assert_close(f(shifted), f(t), atol=1e-5, rtol=0)

    # a wrapped atom is the sum of its images on the real line
    ns = torch.arange(-30, 31)
    images = torch.exp(
        -0.5 * (t[:, None, 0] + 2 * ns - f.x[0, 0, 0]) ** 2 / f.l[0, 0, 0]
    )
    box = torch.exp(-0.5 * (t[:, 1] - f.x[0, 0, 1]) ** 2 / f.l[0, 0, 1])
    a = torch.zeros_like(f.a)
    a[0, 0] = 1.0
    assert_close(f.replace(a=a)(t)[:, 0], images.sum(-1) * box)


def test_periodic_rkhs_inner_reproduces_point_evaluation():
    """An atom of the ambient lengthscale is the kernel section: <k(., c), f> = f(c)."""
    l0 = torch.tensor([0.05, 0.08])
    f = random_mixture(2, k=1, m=3, d=2, l_min=0.1, periodic=MIXED)
    c = torch.tensor([0.3, 0.6])
    section = f.replace(l=l0[None, None, :], x=c[None, None, :], a=torch.ones(1, 1))
    assert_close(rkhs.inner(section, f, l0)[0], f(c)[0])


@pytest.mark.parametrize("x_range", [BOX, STRETCHED], ids=["box", "stretched"])
def test_l2_inner_matches_quadrature_on_the_box(x_range):
    """Box dims integrate over [lo, hi], periodic dims over one period, both over sqrt(2 pi)."""
    f1 = random_mixture(3, k=1, m=4, d=2, l_min=0.01, x_range=x_range, periodic=MIXED)
    f2 = random_mixture(4, k=1, m=3, d=2, l_min=0.01, x_range=x_range, periodic=MIXED)
    midpoints = (2 * torch.arange(400)[:, None] + 1) / 800
    lo, hi = (torch.as_tensor(z).expand(2) for z in x_range)
    axes = lo + (hi - lo) * midpoints
    grid = torch.stack(
        torch.meshgrid(axes[:, 0], axes[:, 1], indexing="ij"), -1
    ).reshape(-1, 2)
    cell = torch.prod((hi - lo) / 400)
    quadrature = torch.sum(f1(grid)[:, 0] * f2(grid)[:, 0]) * cell / (2 * torch.pi)
    assert_close(rkhs.inner(f1, f2, None)[0], quadrature, rtol=1e-3, atol=1e-5)


def test_periodic_inputs_wrap_with_the_range_period():
    f = random_mixture(0, k=2, m=4, d=2, l_min=0.05, x_range=STRETCHED, periodic=MIXED)
    t = torch.rand(7, 2, generator=gen(1))
    shifted = t + torch.tensor([STRETCHED[1][0] - STRETCHED[0][0], 0.0])
    assert_close(f(shifted), f(t), atol=1e-5, rtol=0)


def test_pairwise_squared_distance_is_symmetric_with_a_zero_diagonal():
    f = rkhs.RBFMixture.sample((5, 2, 3, 2), DOMAIN, (0.01, 1.0), generator=gen(0))
    for l0 in (torch.full((2,), 0.005), None):
        d2 = rkhs.pairwise_squared_distance(l0, f)
        assert d2.shape == (5, 5, 2)
        assert bool(torch.all(torch.diagonal(d2, dim1=0, dim2=1) == 0.0))
        assert_close(d2, d2.transpose(0, 1), rtol=1e-6, atol=1e-10)
        assert bool(torch.all(d2 >= 0.0))


def test_pairwise_squared_distance_broadcasts_batches_and_matches_distance():
    f1 = rkhs.RBFMixture.sample((3, 4, 2, 3, 2), DOMAIN, (0.01, 1.0), generator=gen(0))
    f2 = rkhs.RBFMixture.sample((5, 2, 3, 2), DOMAIN, (0.01, 1.0), generator=gen(1))
    l0 = torch.full((2,), 0.005)
    d2 = rkhs.pairwise_squared_distance(l0, f1, f2)
    assert d2.shape == (3, 4, 5, 2)
    assert_close(d2[1, 2, 3], rkhs.distance(f1[1, 2], f2[3], l0) ** 2)


@pytest.mark.parametrize(
    "d,m,periodic,x_range",
    [
        (1, 1, None, BOX),
        (1, 16, None, BOX),
        (2, 16, None, BOX),
        (3, 64, None, BOX),
        (2, 16, (True, False), BOX),
        (2, 16, None, ((0.0, -3.0), (0.5, 3.0))),
    ],
)
def test_sample_has_unit_box_variance(d, m, periodic, x_range):
    domain = rkhs.Domain(*x_range, periodic)
    lo, hi = domain.bounds
    n = 4096

    # clipped to the ranges
    l_range, a_range = (0.01, 1.0), (-3.0, 3.0)
    f = rkhs.RBFMixture.sample(
        (n, m, d), domain, l_range, a_range, generator=gen(10 * m + d)
    )
    assert f.l.shape == f.x.shape == (n, m, d) and f.a.shape == (n, m)
    assert bool((f.l >= l_range[0]).all() & (f.l <= l_range[1]).all())
    assert bool(((f.x >= lo) & (f.x <= hi)).all() & (f.a.abs() <= a_range[1]).all())

    # unclipped l and a: box mean of E f(x)^2 is 1 whatever m and d, up to Monte Carlo error
    f = rkhs.RBFMixture.sample(
        (n, m, d),
        domain,
        (1e-12, 1e12),
        (-1e12, 1e12),
        generator=gen(10 * m + d),
    )
    pts = lo + (hi - lo) * torch.rand(n, d, generator=gen(99))
    assert float(torch.mean(per_sample(f, pts) ** 2)) == pytest.approx(1.0, rel=0.12)


def per_sample(f: rkhs.RBFMixture, pts: torch.Tensor) -> torch.Tensor:
    """f_i(x_i) for a batch of n mixtures (n, m, d) and n points (n, d)."""
    return torch.sum(
        f.a
        * torch.exp(rkhs.log_rbf(pts[:, None, :] - f.x, f.l, f.domain)),
        -1,
    )


@pytest.mark.parametrize("m", [1, 4, 16])
@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("kind", ["bounded", "periodic", "mixed"])
def test_prior_has_unit_box_variance_on_bounded_and_periodic_dims(kind, d, m):
    """Unclipped draws: the box mean of E f(x)^2 is 1 whatever m, d and the periodic dims."""
    periodic = {
        "bounded": None,
        "periodic": (True,) * d,
        "mixed": tuple(i % 2 == 0 for i in range(d)),
    }[kind]
    n = 16384
    f = rkhs.RBFMixture.sample(
        (n, m, d),
        rkhs.Domain(*BOX, periodic),
        (1e-12, 1e12),
        (-1e12, 1e12),
        generator=gen(100 * m + d),
    )
    pts = 2 * torch.rand(n, d, generator=gen(7)) - 1
    # single-atom draws are heavy-tailed: the statistic's sd over seeds is 0.017 at m = 1, d = 2
    assert float(torch.mean(per_sample(f, pts) ** 2)) == pytest.approx(1.0, rel=0.08)


def test_mixtures_carry_their_domain_through_batch_ops():
    f = random_mixture(0, x_range=((0.0, 1.0, 2.0), 3.0), periodic=(True, False, False))
    assert f.batch_shape == (2,) and hash(f.domain) is not None
    batch = rkhs.RBFMixture.stack([f, f])
    assert batch.batch_shape == (2, 2) and batch.unsqueeze(-2).batch_shape == (2, 1, 2)
    assert batch.unsqueeze(0).expand(3, 2, 2).batch_shape == (3, 2, 2)
    assert rkhs.RBFMixture.cat([f, f]).batch_shape == (4,)
    for g in (batch[0], batch.unsqueeze(-2)[0, 0], batch.detach()[1]):
        assert g.domain == f.domain
        assert_close(g(torch.ones(3)), f(torch.ones(3)))
    with pytest.raises(ValueError):
        rkhs.inner(f, random_mixture(1), None)


def test_sample_single_atom_is_not_flat():
    f = rkhs.RBFMixture.sample(
        (4000, 1, 1), DOMAIN, (1e-12, 1e12), (-3.0, 3.0), generator=gen(0)
    )
    assert float(torch.median(torch.sqrt(f.l))) < 1.0
