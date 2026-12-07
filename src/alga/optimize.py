"""Functional Bayesian optimization: minimize a black-box functional over RBF mixtures.

The loop replicates off-the-shelf BoTorch (SingleTaskGP, fit_gpytorch_mll, analytic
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

from typing import Callable, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, Float, Key, Scalar

from . import acquisition, gp, rkhs, utils

# objective(u) -> scalar to minimize, where u(x) evaluates the candidate function (an
# rkhs.RBFMixture on the box x_range) at a point x of shape (d,)
Objective = Callable[..., Scalar]


class Result(NamedTuple):
    """Every evaluated function and value, the best of them, and what each BO step found."""

    f: rkhs.RBFMixture["n k m d"]  # evaluated functions
    y: Float[Array, "n"]  # objective values
    best_f: rkhs.RBFMixture["k m d"]
    best_y: Scalar
    steps: list[acquisition.Step]  # one per suggestion, after the initial design


def fixed_basis(
    key: Key,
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
    prior = rkhs.RBFMixture.sample(key, (k, m, d), x_range, l_range, sigma0=0.0)
    lo, hi = x_range
    u = utils.latin_hypercube_sample(jr.fold_in(key, 1), (m, k * d)).reshape(m, k, d)
    x = utils.rescale(jnp.swapaxes(u, 0, 1), jnp.asarray(lo), jnp.asarray(hi))
    return rkhs.RBFMixture(prior.l, x, jnp.zeros((k, m)), x_range, periodic)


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
    memo: Callable[[Callable[[], Array]], Array] | None = None,
    callback: Callable[[int, rkhs.RBFMixture, float], None] | None = None,
    verbose: bool = False,
) -> Result:
    """Minimize objective over functions u: x_range^d -> R^k represented as RBF mixtures.

    Args:
        objective: called as objective(u), u(x) evaluating the candidate at a point x.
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
        memo: wraps every suggestion as memo(compute) -> (parameter vector, acquisition.Step);
            a caller may return recorded suggestions instead of computing them, e.g. to
            resume a run (with an objective that returns the recorded values).
        callback: called as callback(n, u, y) after every evaluation, n evaluations done.
    """
    if m is None:
        m = 16 if representation == "fixed" else 8
    l_min, l_max = (float(v) for v in rkhs.default_l_range(d, x_range, l_range))
    if fixed_l == "prior":
        median = rkhs.RBFMixture.sample(jr.key(0), (1, m, d), x_range, (l_min, l_max), sigma0=0.0, coverage=coverage, periodic=periodic)
        fixed_l = float(median.l.max())
    if fixed_l is not None:
        l_min = l_max = float(fixed_l)
    init_sampler = sampler if init_sampler is None else init_sampler
    for name in (sampler, init_sampler):
        if name not in ("prior", "uniform"):
            raise ValueError(f"sampler must be 'prior' or 'uniform', not {name!r}")
    lo_x, hi_x = (jnp.broadcast_to(jnp.asarray(z, float), (k, m, d)).ravel() for z in x_range)
    key_rep, key_ref, key_init, key = jr.split(jr.key(seed), 4)

    # representation: a parameter vector z in the box [lo, hi] -> a candidate function
    if representation == "fixed":
        basis = fixed_basis(jr.fold_in(key_rep, 0), d, k, m, x_range, periodic, (l_min, l_max))
        lo, hi = jnp.full(k * m, a_range[0]), jnp.full(k * m, a_range[1])

        def to_function(z: Float[Array, "p"]) -> rkhs.RBFMixture["k m d"]:
            return basis.replace(a=z.reshape(k, m))

    elif representation == "free":
        n_l = 0 if fixed_l is not None else k * m * d  # a fixed lengthscale is not searched
        n_x = k * m * d
        lo = jnp.concatenate([jnp.full(n_l, np.log(l_min)), lo_x, jnp.full(k * m, a_range[0])])
        hi = jnp.concatenate([jnp.full(n_l, np.log(l_max)), hi_x, jnp.full(k * m, a_range[1])])

        def to_function(z: Float[Array, "p"]) -> rkhs.RBFMixture["k m d"]:
            log_l, x, a = z[:n_l], z[n_l : n_l + n_x], z[n_l + n_x :]
            l = jnp.full((k, m, d), l_min) if n_l == 0 else jnp.exp(log_l).reshape(k, m, d)
            return rkhs.RBFMixture(l, x.reshape(k, m, d), a.reshape(k, m), x_range, periodic)

    else:
        raise ValueError(f"representation must be 'fixed' or 'free', not {representation!r}")

    # n candidates as parameter vectors: from the function-space prior, or uniform in the box
    def draw(key: Key, n: int, sampler: str = sampler) -> Float[Array, "n p"]:
        if representation == "free" and sampler == "prior":
            l_range = (l_min, l_max)
            f = rkhs.RBFMixture.sample(key, (n, k, m, d), x_range, l_range, a_range, sigma0, coverage, periodic)
            log_l = [] if n_l == 0 else [jnp.log(f.l).reshape(n, -1)]
            z = jnp.concatenate([*log_l, f.x.reshape(n, -1), f.a.reshape(n, -1)], axis=1)
            return jnp.clip(z, lo, hi)
        return jr.uniform(key, (n, len(lo)), minval=lo, maxval=hi)

    # geometry: squared feature differences between two batches of parameter vectors
    if geometry == "ard":

        def features(z1: Float[Array, "n1 p"], z2: Float[Array, "n2 p"]) -> Float[Array, "n1 n2 p"]:
            u1 = (z1 - lo) / (hi - lo)
            u2 = (z2 - lo) / (hi - lo)
            return jnp.square(u1[:, None, :] - u2[None, :, :])

    elif geometry in ("rkhs", "l2"):
        # ambient rkhs at the smallest atom lengthscale, or L2 on the box
        l0 = jnp.full(d, l_min) if geometry == "rkhs" else None

        def raw(z1: Float[Array, "n1 p"], z2: Float[Array, "n2 p"]) -> Float[Array, "n1 n2 k"]:
            return rkhs.pairwise_squared_distance(l0, jax.vmap(to_function)(z1), jax.vmap(to_function)(z2))

        # each output's distance scaled to one unit-interval coordinate on a reference set
        n_reference = 64
        reference = draw(key_ref, n_reference)
        d2 = raw(reference, reference)
        off_diagonal = ~jnp.eye(n_reference, dtype=bool)[..., None]
        scale = jnp.mean(d2, axis=(0, 1), where=off_diagonal & jnp.isfinite(d2)) * 6.0

        def features(z1: Float[Array, "n1 p"], z2: Float[Array, "n2 p"]) -> Float[Array, "n1 n2 k"]:
            return raw(z1, z2) / scale

    else:
        raise ValueError(f"geometry must be 'ard', 'rkhs' or 'l2', not {geometry!r}")

    def evaluate(z: Float[Array, "p"]) -> float:
        u = to_function(z)
        y = float(objective(u))
        if callback is not None:
            callback(len(ys) + 1, u, y)
        if verbose:
            best = min([y, *ys], key=lambda v: v if np.isfinite(v) else np.inf)
            print(f"Evaluation {len(ys) + 1}: current = {y:.6g}, best = {best:.6g}")
        return y

    # initial design: sampler draws, amplitudes last in both representations
    p = len(lo)
    Z = draw(key_init, n_init, init_sampler)
    if include_zero:
        Z = Z.at[0, -k * m :].set(0.0)
    ys: list[float] = []
    for z in Z:
        ys.append(evaluate(z))

    # buffers grow in powers of two, padded with copies of the first point and nan values,
    # so each size compiles once
    step = eqx.filter_jit(
        lambda key, Z, y_std: acquisition.suggest(key, features, draw, lo, hi, Z, y_std, raw_samples, num_restarts)
    )

    def suggest(key: Key, Z: Float[Array, "n p"], ys: list[float]) -> tuple[Float[Array, "p"], acquisition.Step]:
        n = len(ys)
        size = 1 << max(n - 1, 1).bit_length()
        Zp = jnp.concatenate([Z, jnp.broadcast_to(Z[0], (size - n, p))])
        yp = jnp.concatenate([jnp.asarray(ys), jnp.full(size - n, jnp.nan)])
        y_std, _, _ = gp.standardize(yp)
        return step(key, Zp, y_std)

    steps: list[acquisition.Step] = []
    while len(ys) < budget:
        key, sub = jr.split(key)
        compute = lambda: suggest(sub, Z, ys)  # noqa: E731
        z, info = compute() if memo is None else memo(compute)
        z = jnp.asarray(z)
        steps.append(info)
        Z = jnp.concatenate([Z, z[None]])
        ys.append(evaluate(z))

    fs = jax.vmap(to_function)(Z)
    y = jnp.asarray(ys)
    best = int(jnp.argmin(jnp.where(jnp.isfinite(y), y, jnp.inf)))
    return Result(fs, y, jax.tree.map(lambda z: z[best], fs), y[best], steps)
