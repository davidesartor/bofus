"""Our functional BO loop: per-atom RBF mixtures, ambient-RKHS or L2 GP, MC/analytic log EI."""

from jaxtyping import Array, Float, Scalar

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from bofus import acquisition, gp, kernels, rkhs
from targets import TestFunction


def expand_to(fs: rkhs.RBFMixture["n o m d"], ys: Float[Array, "n"], size: int):
    """Grow the observation axis to size, filling new slots with zeroed copies of the first."""

    def expand(x: Float[Array, "n ..."], fill: Array) -> Float[Array, "size ..."]:
        return jnp.concat([x, jnp.broadcast_to(fill, (size - len(x), *fill.shape))])

    first = jax.tree.map(lambda z: z[0], fs)
    fs = jax.tree.map(expand, fs, first._replace(a=jnp.zeros_like(first.a)))
    ys = expand(ys, jnp.asarray(jnp.nan))
    return fs, ys


def run(
    seed: int,
    target_fn: TestFunction,
    profile: kernels.Profile,
    m: int,
    initial_acquisitions: int,
    budget: int,
    batch_size: int = 1,
    l_range: tuple[float, float | None] = (1e-3, None),
    a_range: tuple[Scalar, Scalar] = (jnp.asarray(-3.0), jnp.asarray(3.0)),
    fixed_l: float | None = None,
    distance: str = "rkhs",
    save_path: str | None = None,
    checkpoint_every: int = 8,
    resume: tuple[rkhs.RBFMixture, Float[Array, "n"]] | None = None,
    verbose: bool = False,
) -> tuple[rkhs.RBFMixture["n o m d"], Float[Array, "n"]]:
    """Sequential EI loop doubling the basis size up to m, each stage doubling the observations.
    The last stage (m atoms) runs on until budget observations.
    Resume continues from a checkpointed (fs, ys) as if never interrupted.
    """
    key, key_init = jr.split(jr.key(seed))
    d, k = target_fn.d, target_fn.k

    # no cap defaults to d: the coverage lengthscale of the prior grows linearly with d
    l_min, l_max = (fixed_l, fixed_l) if fixed_l is not None else l_range
    l_max = d if l_max is None else l_max
    l_range = (jnp.asarray(l_min), jnp.asarray(l_max, dtype=float))

    # closed loop control marks inputs folded from (sin, cos) pairs as wrapping
    periodic = getattr(target_fn, "periodic", None)
    x_range = (-1.0, 1.0)  # targets act on [-1, 1]^d

    # rkhs distance at the smallest lengthscale, or L2 on the box
    l0 = jnp.broadcast_to(l_range[0], (d,)) if distance == "rkhs" else None

    # checkpoints record the known optimum of the target, nan if it has none
    optimum = getattr(target_fn, "optimum", None)
    optimum = np.nan if optimum is None else optimum

    schedule = [1 << s for s in range((m - 1).bit_length())] + [m]

    if resume is None:
        # initial design from the mixture prior of the first stage
        shape = (initial_acquisitions, k, schedule[0], d)
        fs = rkhs.RBFMixture.sample(key_init, shape, l_range, a_range, x_range)
        # control targets: the first design point is the zero action (idle), a floor to beat
        if hasattr(target_fn, "env_id"):
            fs = fs._replace(a=fs.a.at[0].set(0.0))
        ys = []
        for i in range(initial_acquisitions):
            f = jax.tree.map(lambda z: z[i], fs)
            ys.append(target_fn(f, x_range=x_range, periodic=periodic))
        ys = jnp.asarray(ys)
    else:
        # replay the key splits of the acquisitions already made (one per batch)
        fs, ys = resume
        for _ in range(-(-(len(ys) - initial_acquisitions) // batch_size)):
            key, _ = jr.split(key)

    i, stage_end = len(ys), initial_acquisitions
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
                key_fit,
                fs,
                ys,
                profile=profile,
                x_range=x_range,
                l0=l0,
                periodic=periodic,
            )
            f_batch = acquisition.optimize_expected_improvement(
                key_acq, surrogate, l_range, a_range, batch_size=batch_size
            )

            # Evaluate and store each candidate, truncating the batch at the stage end
            for j in range(min(batch_size, stage_end - i)):
                f = jax.tree.map(lambda z: z[j], f_batch)
                fs = jax.tree.map(lambda z, w: z.at[i].set(w), fs, f)
                ys = ys.at[i].set(target_fn(f, x_range=x_range, periodic=periodic))

                if verbose:
                    best = jnp.nanmin(ys)
                    print(
                        f"Iteration {i + 1} (m={m_stage}): current = {ys[i]:.6g}, best = {best:.6g}"
                    )
                i += 1

            # checkpoint every few acquisitions so long runs are inspectable mid-flight
            if save_path is not None and (i % checkpoint_every == 0 or i == stage_end):
                np.savez(
                    save_path,
                    l=fs.l[:i],
                    x=fs.x[:i],
                    a=fs.a[:i],
                    y=ys[:i],
                    optimum=optimum,
                )

    return jax.tree.map(lambda z: z[:i], fs), ys[:i]


class _OracleTarget:
    """Expose the oracle as the TestFunction that run() expects."""

    def __init__(self, oracle, problem, control: bool):
        self.oracle, self.d, self.k = oracle, problem.d, problem.k
        self.periodic, self.optimum = problem.periodic, problem.optimum
        if control:
            self.env_id = problem.name  # run() starts control targets from the idle action

    def __call__(self, f, **f_kwargs):
        return self.oracle(f)


PROFILES = dict(
    rbf=kernels.rbf,
    matern12=kernels.matern12,
    matern32=kernels.matern32,
    matern52=kernels.matern52,
)
