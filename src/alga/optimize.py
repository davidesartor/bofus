"""Functional Bayesian optimization: minimize a black-box functional over RBF mixtures.

The loop is off-the-shelf BoTorch (SingleTaskGP, fit_gpytorch_mll, analytic
LogExpectedImprovement, optimize_acqf, see gp.py and acquisition.py). Only two things vary:
- representation: how a parameter vector z in a box maps to a candidate function,
  "fixed" (the amplitudes of a fixed RBF basis) or "free" (every atom's log squared
  lengthscale, center and amplitude);
- geometry: how two candidates are compared, "ard" (BoTorch's ARD kernel on the parameter
  vector normalized to the unit cube) or "rkhs" / "l2" (the same kernel on function-space
  distances, one lengthscale per output).
Free atoms can also be drawn differently (sampler): from the function-space prior
(rkhs.RBFMixture.sample) or uniformly in the parameter box, as BoTorch would.

Function-space features: per output o, the squared distance between candidates is divided
by its mean over a fixed reference set of 64 sampler draws, times 1/6, so each
output distance has the scale of one unit-interval coordinate (E[(u - v)^2] = 1/6 for
u, v ~ U(0, 1)); the GP then sees one feature per output.
"""

from typing import Any, Callable, NamedTuple, TypeVar

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor

from . import acquisition, gp, rkhs, utils
from .utils import DTYPE

# objective(u) -> scalar to minimize, where u(x) evaluates the candidate function (an
# rkhs.RBFMixture on the box x_range) at points x of shape (..., d)
Objective = Callable[[rkhs.RBFMixture], Any]
T = TypeVar("T")


class Result(NamedTuple):
    """Every evaluated function and value, the best of them, and what each BO step found."""

    f: rkhs.RBFMixture["n k m d"]  # evaluated functions
    y: Float[Tensor, "n"]  # objective values
    best_f: rkhs.RBFMixture["k m d"]
    best_y: float
    steps: list[acquisition.Step]  # one per suggestion, after the initial design


def seeded(*entropy: int) -> torch.Generator:
    """A torch generator seeded from a numpy SeedSequence of the given entropy."""
    seed = int(np.random.SeedSequence(list(entropy)).generate_state(1)[0])
    return torch.Generator().manual_seed(seed)


def fixed_basis(
    seed: int,
    d: int,
    k: int,
    m: int,
    x_range: rkhs.XRange = (-1.0, 1.0),
    periodic: tuple[bool, ...] | None = None,
    l_range: rkhs.LRange | tuple[None, None] = (None, None),
) -> rkhs.RBFMixture["k m d"]:
    """m RBF atoms per output at Latin hypercube centers, all with the prior's coverage
    lengthscale for m atoms (its median, no spread; l_range as rkhs.default_l_range), and
    zero amplitudes: set them with basis.replace(a=...).
    """
    prior = rkhs.RBFMixture.sample((k, m, d), x_range, l_range, sigma0=0.0, generator=seeded(seed, 0))
    lo, hi = (rkhs.as_tensor(v) for v in x_range)
    u = utils.latin_hypercube_sample((m, k, d), seeded(seed, 1))
    x = utils.rescale(u.transpose(0, 1), lo, hi)
    return rkhs.RBFMixture(prior.l, x, torch.zeros(k, m, dtype=DTYPE), x_range, periodic)


def minimize(
    objective: Objective,
    d: int,
    k: int,
    budget: int,
    *,
    n_init: int = 8,
    m: int | None = None,
    x_range: rkhs.XRange = (-1.0, 1.0),
    periodic: tuple[bool, ...] | None = None,
    representation: str = "free",
    geometry: str = "rkhs",
    fixed_l: float | str | None = None,
    l_range: tuple[float | None, float | None] = (None, None),
    a_range: tuple[float, float] = (-3.0, 3.0),
    sampler: str = "prior",
    init_sampler: str | None = None,
    sigma0: float = 1.0,
    coverage: float = 1.0,
    raw_samples: int = 512,
    num_restarts: int = 10,
    include_zero: bool = False,
    seed: int = 0,
    memo: Callable[[Callable[[], T]], T] | None = None,
    callback: Callable[[int, rkhs.RBFMixture, float], None] | None = None,
    verbose: bool = False,
) -> Result:
    """Minimize objective over functions u: x_range^d -> R^k represented as RBF mixtures.

    Args:
        objective: called as objective(u), u(x) evaluating the candidate at points x.
        d, k: input and output dimension of the candidate functions.
        budget: total evaluations, the n_init initial design included.
        n_init: initial design size, sampler draws.
        m: atoms per output, default 16 for the fixed basis and 8 free atoms.
        representation: "free" (per-atom log l, x, a) or "fixed" (amplitudes of m atoms at
            Latin hypercube centers with the prior's coverage lengthscale).
        geometry: "rkhs" (ambient RKHS at the smallest lengthscale), "l2" (L2 on the box) or
            "ard" (ARD kernel on the normalized parameter vector).
        fixed_l: share this squared lengthscale across atoms (non-adaptive, as in our
            NeurIPS 2026 paper) instead of learning one per atom; "prior" uses the prior's
            median for m atoms (the fixed basis's lengthscale).
        l_range: squared lengthscale bounds; None defaults to 1e-3 w^2 and d w^2 for the box
            half-width w.
        a_range: amplitude bounds.
        sampler: how free atoms are drawn for the initial design, the acquisition's raw
            samples and the feature reference set: "prior" (rkhs.RBFMixture.sample with
            sigma0 and coverage, clipped to the box) or "uniform" (uniform in the parameter
            box: log l, x and a). The fixed basis always draws amplitudes uniformly in a_range.
        init_sampler: the sampler of the initial design only, default sampler.
        raw_samples, num_restarts: acquisition optimizer settings, as BoTorch's optimize_acqf.
        include_zero: make the first initial design point the zero function (e.g. the idle
            action in control), a floor the search starts from.
        seed: every draw, BoTorch's included, derives from it; step i reseeds from (seed, i).
        memo: wraps every suggestion as memo(compute) -> (parameter vector, acquisition.Step);
            a caller may return recorded suggestions instead of computing them, e.g. to
            resume a run (with an objective that returns the recorded values).
        callback: called as callback(n, u, y) after every evaluation, n evaluations done.
    """
    if m is None:
        m = 16 if representation == "fixed" else 8
    l_min, l_max = (float(v) for v in rkhs.default_l_range(d, x_range, l_range))
    if fixed_l == "prior":
        median = rkhs.RBFMixture.sample((1, m, d), x_range, (l_min, l_max), sigma0=0.0, coverage=coverage, periodic=periodic)
        fixed_l = float(median.l.max())
    if fixed_l is not None:
        l_min = l_max = float(fixed_l)
    init_sampler = sampler if init_sampler is None else init_sampler
    for name in (sampler, init_sampler):
        if name not in ("prior", "uniform"):
            raise ValueError(f"sampler must be 'prior' or 'uniform', not {name!r}")
    lo_x, hi_x = (torch.broadcast_to(rkhs.as_tensor(v), (k, m, d)).reshape(-1) for v in x_range)
    full = lambda n, v: torch.full((n,), float(v), dtype=DTYPE)  # noqa: E731

    # representation: a parameter vector z in the box [lo, hi] -> a candidate function
    if representation == "fixed":
        basis = fixed_basis(seed, d, k, m, x_range, periodic, (l_min, l_max))
        lo, hi = full(k * m, a_range[0]), full(k * m, a_range[1])

        def to_function(z: Float[Tensor, "*s p"]) -> rkhs.RBFMixture["*s k m d"]:
            *s, _ = z.shape
            l, x = (v.expand(*s, k, m, d) for v in (basis.l, basis.x))
            return basis.replace(l=l, x=x, a=z.reshape(*s, k, m))

    elif representation == "free":
        n_l = 0 if fixed_l is not None else k * m * d  # a fixed lengthscale is not searched
        n_x = k * m * d
        lo = torch.cat([full(n_l, np.log(l_min)), lo_x, full(k * m, a_range[0])])
        hi = torch.cat([full(n_l, np.log(l_max)), hi_x, full(k * m, a_range[1])])

        def to_function(z: Float[Tensor, "*s p"]) -> rkhs.RBFMixture["*s k m d"]:
            *s, _ = z.shape
            log_l, x, a = z[..., :n_l], z[..., n_l : n_l + n_x], z[..., n_l + n_x :]
            l = torch.full((*s, k, m, d), l_min, dtype=DTYPE) if n_l == 0 else torch.exp(log_l).reshape(*s, k, m, d)
            return rkhs.RBFMixture(l, x.reshape(*s, k, m, d), a.reshape(*s, k, m), x_range, periodic)

    else:
        raise ValueError(f"representation must be 'fixed' or 'free', not {representation!r}")

    # n candidates as parameter vectors: from the function-space prior, or uniform in the box
    def draw(generator: torch.Generator | None, n: int, sampler: str = sampler) -> Float[Tensor, "n p"]:
        if representation == "free" and sampler == "prior":
            f = rkhs.RBFMixture.sample((n, k, m, d), x_range, (l_min, l_max), a_range, sigma0, coverage, periodic, generator)
            log_l = [] if n_l == 0 else [torch.log(f.l).reshape(n, -1)]
            z = torch.cat([*log_l, f.x.reshape(n, -1), f.a.reshape(n, -1)], dim=1)
            return torch.clamp(z, lo, hi)
        return lo + (hi - lo) * torch.rand(n, len(lo), generator=generator, dtype=DTYPE)

    to_unit = lambda z: (z - lo) / (hi - lo)  # noqa: E731
    from_unit = lambda u: lo + u * (hi - lo)  # noqa: E731

    # geometry: the stock ARD kernel on the unit cube, or squared function-space distances
    if geometry == "ard":
        features, n_features = None, None

    elif geometry in ("rkhs", "l2"):
        # ambient rkhs at the smallest atom lengthscale, or L2 on the box
        l0 = torch.full((d,), l_min, dtype=DTYPE) if geometry == "rkhs" else None

        def raw(z1: Float[Tensor, "... n1 p"], z2: Float[Tensor, "... n2 p"]) -> Float[Tensor, "... n1 n2 k"]:
            return rkhs.pairwise_squared_distance(l0, to_function(z1), to_function(z2))

        # each output's distance scaled to one unit-interval coordinate on a reference set
        n_reference = 64
        reference = draw(seeded(seed, 1), n_reference)
        d2 = raw(reference, reference)
        counted = ~torch.eye(n_reference, dtype=torch.bool)[..., None] & torch.isfinite(d2)
        scale = torch.where(counted, d2, 0.0).sum((0, 1)) / counted.sum((0, 1)) * 6.0

        def features(u1: Float[Tensor, "... n1 p"], u2: Float[Tensor, "... n2 p"]) -> Float[Tensor, "... n1 n2 k"]:
            return raw(from_unit(u1), from_unit(u2)) / scale

        n_features = k

    else:
        raise ValueError(f"geometry must be 'ard', 'rkhs' or 'l2', not {geometry!r}")

    ys: list[float] = []

    def evaluate(z: Float[Tensor, "p"]) -> float:
        u = to_function(z)
        y = float(objective(u))
        if callback is not None:
            callback(len(ys) + 1, u, y)
        if verbose:
            best = min([y, *ys], key=lambda v: v if np.isfinite(v) else np.inf)
            print(f"Evaluation {len(ys) + 1}: current = {y:.6g}, best = {best:.6g}")
        return y

    # initial design: sampler draws, amplitudes last in both representations
    Z = draw(seeded(seed, 2), n_init, init_sampler)
    if include_zero:
        Z[0, -k * m :] = 0.0
    for z in Z:
        ys.append(evaluate(z))

    def suggest(step: int, Z: Float[Tensor, "n p"], ys: list[float]) -> tuple[np.ndarray, acquisition.Step]:
        """One BO step, BoTorch's global torch RNG reseeded from (seed, step) and restored."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seeded(seed, 3, step).initial_seed()))
            y = torch.tensor(ys, dtype=DTYPE)
            model = gp.fit(to_unit(Z), y, features, n_features)
            best_f = float(torch.max(-y[torch.isfinite(y)]))
            u, info = acquisition.suggest(model, best_f, lambda n: to_unit(draw(None, n)), raw_samples, num_restarts)
        return from_unit(u).numpy(), info

    steps: list[acquisition.Step] = []
    while len(ys) < budget:
        compute = lambda: suggest(len(steps), Z, ys)  # noqa: E731
        z, info = compute() if memo is None else memo(compute)
        z = torch.as_tensor(np.asarray(z), dtype=DTYPE)
        steps.append(info)
        Z = torch.cat([Z, z[None]])
        ys.append(evaluate(z))

    fs = to_function(Z)
    y = torch.tensor(ys, dtype=DTYPE)
    best = int(torch.argmin(torch.where(torch.isfinite(y), y, torch.inf)))
    return Result(fs, y, fs[best], float(y[best]), steps)
