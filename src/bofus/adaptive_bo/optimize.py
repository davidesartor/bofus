"""Functional Bayesian optimization: minimize a black-box functional over RBF mixtures."""

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jaxtyping import Array, Float, Scalar

from . import acquisition, gp, kernels, rkhs

# objective(u, x_range=..., periodic=...) -> scalar to minimize, where u(x, x_range=...,
# periodic=...) evaluates the candidate function at a point x of shape (d,)
Objective = Callable[..., Scalar]


class Result(NamedTuple):
    """Every evaluated function and value, and the best of them."""

    f: rkhs.RBFMixture["n k m d"]  # evaluated functions, padded atoms have zero amplitude
    y: Float[Array, "n"]  # objective values
    best_f: rkhs.RBFMixture["k m d"]
    best_y: Scalar


def expand_to(fs: rkhs.RBFMixture["n o m d"], ys: Float[Array, "n"], size: int):
    """Grow the observation axis to size, filling new slots with zeroed copies of the first."""

    def expand(x: Float[Array, "n ..."], fill: Array) -> Float[Array, "size ..."]:
        return jnp.concat([x, jnp.broadcast_to(fill, (size - len(x), *fill.shape))])

    first = jax.tree.map(lambda z: z[0], fs)
    fs = jax.tree.map(expand, fs, first._replace(a=jnp.zeros_like(first.a)))
    ys = expand(ys, jnp.asarray(jnp.nan))
    return fs, ys


def minimize(
    objective: Objective,
    d: int,
    k: int,
    budget: int,
    *,
    n_init: int = 8,
    m: int = 8,
    x_range: rkhs.XRange = (-1.0, 1.0),
    periodic: tuple[bool, ...] | None = None,
    profile: kernels.Profile = kernels.matern52,
    distance: str = "rkhs",
    fixed_l: float | None = None,
    l_range: tuple[float | None, float | None] = (None, None),
    a_range: tuple[float, float] = (-3.0, 3.0),
    batch_size: int = 1,
    include_zero: bool = False,
    seed: int = 0,
    resume: tuple[rkhs.RBFMixture, Float[Array, "n"]] | None = None,
    callback: Callable[[int, rkhs.RBFMixture, Float[Array, "n"]], None] | None = None,
    verbose: bool = False,
) -> Result:
    """Minimize objective over functions u: x_range^d -> R^k represented as RBF mixtures.

    Sequential (batch) EI loop on a GP over functions. The number of atoms doubles in stages
    up to m, each stage doubling the observations; the last stage runs until budget.

    Args:
        objective: called as objective(u, x_range=x_range, periodic=periodic).
        d, k: input and output dimension of the candidate functions.
        budget: total evaluations, the n_init initial design included.
        distance: "rkhs" (ambient RKHS at the smallest lengthscale) or "l2" (L2 on the box).
        fixed_l: share this squared lengthscale across atoms (non-adaptive, as in our
            NeurIPS 2026 paper) instead of learning one per atom.
        l_range: squared lengthscale bounds; None defaults to 1e-3 w^2 and d w^2 for the box
            half-width w (the coverage lengthscale of the prior grows linearly with d).
        include_zero: make the first initial design point the zero function (e.g. the idle
            action in control), a floor the search starts from.
        resume: (f, y) of earlier evaluations to continue from as if never interrupted.
        callback: called as callback(n, f, y) after every evaluation, with the first n valid.
    """
    key, key_init = jr.split(jr.key(seed))
    lo, hi = x_range
    w2 = float(np.max((np.asarray(hi) - np.asarray(lo)) / 2) ** 2)
    l_min = 1e-3 * w2 if l_range[0] is None else l_range[0]
    l_max = d * w2 if l_range[1] is None else l_range[1]
    if fixed_l is not None:
        l_min = l_max = fixed_l
    l_range = (jnp.asarray(l_min, dtype=float), jnp.asarray(l_max, dtype=float))
    a_range = tuple(jnp.asarray(a, dtype=float) for a in a_range)

    # rkhs distance at the smallest lengthscale, or L2 on the box
    if distance not in ("rkhs", "l2"):
        raise ValueError(f"distance must be 'rkhs' or 'l2', not {distance!r}")
    l0 = jnp.broadcast_to(l_range[0], (d,)) if distance == "rkhs" else None

    schedule = [1 << s for s in range((m - 1).bit_length())] + [m]

    def evaluate(f) -> Scalar:
        return objective(f, x_range=x_range, periodic=periodic)

    if resume is None:
        # initial design from the mixture prior of the first stage
        fs = rkhs.RBFMixture.sample(key_init, (n_init, k, schedule[0], d), l_range, a_range, x_range)
        if include_zero:
            fs = fs._replace(a=fs.a.at[0].set(0.0))
        ys = []
        for i in range(n_init):
            ys.append(evaluate(jax.tree.map(lambda z: z[i], fs)))
            if callback is not None:
                callback(i + 1, fs, jnp.asarray(ys + [jnp.nan] * (n_init - i - 1)))
        ys = jnp.asarray(ys)
    else:
        # replay the key splits of the acquisitions already made (one per batch)
        fs, ys = resume
        for _ in range(-(-(len(ys) - n_init) // batch_size)):
            key, _ = jr.split(key)

    i, stage_end = len(ys), n_init
    for m_stage in schedule:
        stage_end = budget if m_stage == m else min(budget, 2 * stage_end)
        if i >= stage_end:
            continue

        # inert atoms from the prior, zero amplitude keeps the stored evaluations
        if m_stage > fs.l.shape[-2]:
            key_pad = jr.fold_in(key_init, m_stage)
            fs = fs.pad_to(key_pad, m_stage, l_range, x_range)

        while i < stage_end:
            # grow the buffers in powers of two, so each size compiles once
            if i == len(ys):
                fs, ys = expand_to(fs, ys, min(stage_end, 1 << i.bit_length()))

            key, key_step = jr.split(key)
            key_fit, key_acq = jr.split(key_step)
            surrogate = gp.GaussianProcess.fit(
                key_fit, fs, ys, profile=profile, x_range=x_range, l0=l0, periodic=periodic
            )
            f_batch = acquisition.optimize_expected_improvement(
                key_acq, surrogate, l_range, a_range, batch_size=batch_size
            )

            # evaluate and store each candidate, truncating the batch at the stage end
            for j in range(min(batch_size, stage_end - i)):
                f = jax.tree.map(lambda z: z[j], f_batch)
                fs = jax.tree.map(lambda z, w: z.at[i].set(w), fs, f)
                ys = ys.at[i].set(evaluate(f))
                i += 1
                if verbose:
                    print(f"Iteration {i} (m={m_stage}): current = {ys[i - 1]:.6g}, best = {jnp.nanmin(ys):.6g}")
                if callback is not None:
                    callback(i, fs, ys)

    fs, ys = jax.tree.map(lambda z: z[:i], fs), ys[:i]
    best = jnp.nanargmin(ys)
    return Result(fs, ys, jax.tree.map(lambda z: z[best], fs), ys[best])
