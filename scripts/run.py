import argparse
import math
import os
from functools import partial

import numpy as np

from jaxtyping import Array, Float, Scalar
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.random as jr

from einops import rearrange

from bofus import gp, kernels, rkhs, acquisition
from targets import (
    TestFunction,
    Ridge,
    Projection,
    gymnasium,
)
from vlse import (
    GramacyLee,
    Ackley,
    Hartmann3,
    Rosenbrock,
    Michalewicz,
)


def run(
    seed: int,
    target_fn: TestFunction,
    profile: kernels.Profile,
    m: int,
    initial_acquisitions: int,
    budget: int,
    pool_atoms: int = 4,
    batch_size: int = 1,
    l_range: tuple[float, float | None] = (1e-3, None),
    a_range: tuple[Scalar, Scalar] = (jnp.asarray(-3.0), jnp.asarray(3.0)),
    distance: str = "rkhs",
    atoms_per_dim: float = 1.0,
    prune_rho: float | None = None,
    save_path: str | None = None,
    checkpoint_every: int = 8,
    resume: tuple[rkhs.RBFMixture, Float[Array, "n o p"], Float[Array, "n"]]
    | None = None,
    verbose: bool = False,
) -> tuple[rkhs.RBFMixture["p d"], Float[Array, "n o p"], Float[Array, "n"]]:
    """Sequential EI loop over amplitude vectors on a shared pool of frozen atoms.
    The pool starts as the atoms of the initial design and gains pool_atoms per step.
    With prune_rho each candidate drops atoms within that share of its EI gain (BONSAI).
    Resume continues from a checkpointed (atoms, A, ys) as if never interrupted.
    """
    key, key_init = jr.split(jr.key(seed))
    d, k = target_fn.d, target_fn.k

    # no cap defaults to d: the coverage lengthscale of the prior grows linearly with d
    l_max = d if l_range[1] is None else l_range[1]
    l_range = (jnp.asarray(l_range[0]), jnp.asarray(l_max, dtype=float))

    # input weight atoms linear in d, rounded up to a power of two; none gives the box weight
    n_atoms = 1 if atoms_per_dim <= 0 else 1 << math.ceil(math.log2(atoms_per_dim * d))

    # closed loop control marks inputs folded from (sin, cos) pairs as wrapping
    periodic = getattr(target_fn, "periodic", None)
    x_range = (-1.0, 1.0)  # targets act on [-1, 1]^d

    # rkhs distance at the smallest lengthscale, or L2 on the line
    l0 = jnp.broadcast_to(l_range[0], (d,)) if distance == "rkhs" else None

    # checkpoints record the known optimum of the target, nan if it has none
    optimum = getattr(target_fn, "optimum", None)
    optimum = np.nan if optimum is None else optimum

    def evaluate(atoms: rkhs.RBFMixture["p d"], alpha: Float[Array, "o p"]) -> Scalar:
        return target_fn(rkhs.mixture(atoms, alpha), x_range=x_range, periodic=periodic)

    if resume is None:
        # initial design of one prior atom per output, each its own pool atom
        shape = (initial_acquisitions, k, 1, d)
        fs = rkhs.RBFMixture.sample(key_init, shape, l_range, a_range, x_range)
        atoms = rkhs.RBFMixture(
            rearrange(fs.l, "n o 1 d -> (n o) d"),
            rearrange(fs.x, "n o 1 d -> (n o) d"),
            jnp.ones(initial_acquisitions * k),
        )
        own_atom = rearrange(jnp.eye(len(atoms.a)), "(n o) p -> n o p", o=k)
        A = fs.a * own_atom
        # control targets: the first design point is the zero action (idle), a floor to beat
        if hasattr(target_fn, "env_id"):
            A = A.at[0].set(0.0)
        ys = jnp.asarray([evaluate(atoms, alpha) for alpha in A])
    else:
        # replay the key splits of the acquisitions already made (one per batch)
        atoms, A, ys = resume
        for _ in range(-(-(len(ys) - initial_acquisitions) // batch_size)):
            key, _ = jr.split(key)

    i, n_pool = len(ys), len(atoms.a)
    while i < budget:
        # grow the observations and the pool in powers of two, so each size compiles once
        if i == len(ys):
            pad = min(budget, 1 << i.bit_length()) - i
            A = jnp.concat([A, jnp.zeros((pad, *A.shape[1:]))])
            ys = jnp.concat([ys, jnp.full(pad, jnp.nan)])
        if n_pool + pool_atoms > len(atoms.a):
            pad = (1 << (n_pool + pool_atoms - 1).bit_length()) - len(atoms.a)
            # inert copies of the first atom, never active before being overwritten
            atoms = jax.tree.map(
                lambda z: jnp.concat([z, jnp.broadcast_to(z[0], (pad, *z.shape[1:]))]),
                atoms,
            )
            A = jnp.pad(A, ((0, 0), (0, 0), (0, pad)))
        active = jnp.arange(len(atoms.a)) < n_pool

        key, key_step = jr.split(key)
        key_fit, key_acq, key_pool = jr.split(key_step, 3)
        surrogate = gp.GaussianProcess.fit(
            key_fit,
            atoms,
            active,
            A,
            ys,
            profile=profile,
            x_range=x_range,
            l0=l0,
            periodic=periodic,
            n_atoms=n_atoms,
        )
        alpha_batch = acquisition.optimize_expected_improvement(
            key_acq,
            surrogate,
            active,
            a_range,
            m,
            batch_size=batch_size,
            prune_rho=prune_rho,
        )

        # Evaluate and store each candidate, truncating the batch at the budget
        for alpha in alpha_batch[: budget - i]:
            A = A.at[i].set(alpha)
            ys = ys.at[i].set(evaluate(atoms, alpha))

            if verbose:
                best = jnp.nanmin(ys)
                print(
                    f"Iteration {i + 1} (pool={n_pool}): current = {ys[i]:.6g}, best = {best:.6g}"
                )
            i += 1

        # new atoms where the pool spans least under the weight just fitted
        new = acquisition.propose_atoms(
            key_pool, surrogate, active, l_range, pool_atoms, m
        )
        atoms = jax.tree.map(
            lambda z, w: z.at[n_pool : n_pool + pool_atoms].set(w), atoms, new
        )
        n_pool += pool_atoms

        # checkpoint every few acquisitions so long runs are inspectable mid-flight
        if save_path is not None and (i % checkpoint_every == 0 or i == budget):
            np.savez(
                save_path,
                pool_l=atoms.l[:n_pool],
                pool_x=atoms.x[:n_pool],
                a=A[:i, :, :n_pool],
                y=ys[:i],
                optimum=optimum,
            )

    atoms = jax.tree.map(lambda z: z[:n_pool], atoms)
    return atoms, A[:i, :, :n_pool], ys[:i]


def load_candidates(checkpoint) -> rkhs.RBFMixture["n o p d"]:
    """Checkpointed candidates as mixtures on their pool, numpy views broadcast without a copy.
    Checkpoints from before the pool store one mixture (l, x, a) per candidate.
    """
    if "pool_l" not in checkpoint:
        return rkhs.RBFMixture(*(checkpoint[z] for z in "lxa"))
    a, pool_l, pool_x = (checkpoint[z] for z in ("a", "pool_l", "pool_x"))
    shape = (*a.shape, pool_x.shape[-1])
    return rkhs.RBFMixture(
        np.broadcast_to(pool_l, shape), np.broadcast_to(pool_x, shape), a
    )


def suite_of(target: str) -> str:
    """Results folder grouping a target with its benchmark suite."""
    if target.endswith("_ridge"):
        return "ridges"
    if target.endswith("_projection"):
        return "projections"
    return "openloop" if target.endswith("-open-loop") else "closedloop"


target_fns = dict(
    gramacylee_ridge=partial(Ridge, GramacyLee(normalized=True)),
    ackley_ridge=partial(Ridge, Ackley(d=2, normalized=True)),
    hartmann_ridge=partial(Ridge, Hartmann3(normalized=True)),
    rosenbrock_ridge=partial(Ridge, Rosenbrock(d=4, normalized=True)),
    michalewicz_ridge=partial(Ridge, Michalewicz(d=5, normalized=True)),
    gramacylee_projection=partial(Projection, GramacyLee(normalized=True)),
    ackley_projection=partial(Projection, Ackley(d=2, normalized=True)),
    hartmann_projection=partial(Projection, Hartmann3(normalized=True)),
    rosenbrock_projection=partial(Projection, Rosenbrock(d=4, normalized=True)),
    michalewicz_projection=partial(Projection, Michalewicz(d=5, normalized=True)),
    **gymnasium.ENVS,
    **{
        f"{env_id}-open-loop": partial(cls, open_loop=True)
        for env_id, cls in gymnasium.ENVS.items()
    },
)


if __name__ == "__main__":
    profiles_options = dict(
        rbf=kernels.rbf,
        matern12=kernels.matern12,
        matern32=kernels.matern32,
        matern52=kernels.matern52,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--target_fn", choices=list(target_fns), required=True)
    parser.add_argument("--profile", choices=list(profiles_options), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--distance", choices=["rkhs", "l2"], default="rkhs")
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--initial_acquisitions", type=int, default=8)
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument(
        "--atoms_per_dim",
        type=float,
        default=1.0,
        help="input weight atoms per input dimension, rounded up to a power of two (0: box weight)",
    )
    parser.add_argument(
        "--pool_atoms",
        type=int,
        default=4,
        help="atoms added to the shared pool after each acquisition",
    )
    parser.add_argument(
        "--prune_rho",
        type=float,
        default=None,
        help="drop atoms from each candidate within this share of its EI gain (BONSAI)",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--results_dir", default="papers/tbd/results")
    args = parser.parse_args()
    target_fn = target_fns[args.target_fn]()
    profile = profiles_options[args.profile]

    method = f"ours_{args.distance}_pool{args.pool_atoms}"
    if args.atoms_per_dim > 0:
        method += f"_rho{args.atoms_per_dim:g}"
    if args.prune_rho is not None:
        method += f"_prune{args.prune_rho:g}"
    suite = suite_of(args.target_fn)
    save_dir = f"{args.results_dir}/{suite}/{args.target_fn}/{method}/{args.profile}"
    os.makedirs(save_dir, exist_ok=True)
    save_path = f"{save_dir}/seed_{args.seed}_m_{args.m}.npz"

    resume = None
    if os.path.exists(save_path):
        checkpoint = np.load(save_path)
        if len(checkpoint["y"]) >= args.budget:
            print(f"already complete: {save_path}")
            raise SystemExit(0)
        if len(checkpoint["y"]) >= args.initial_acquisitions:
            ys = jnp.asarray(checkpoint["y"])
            pool_l, pool_x = (jnp.asarray(checkpoint[z]) for z in ("pool_l", "pool_x"))
            atoms = rkhs.RBFMixture(pool_l, pool_x, jnp.ones(len(pool_l)))
            resume = atoms, jnp.asarray(checkpoint["a"]), ys
            print(f"resuming from {len(ys)} acquisitions: {save_path}")

    run(
        seed=args.seed,
        target_fn=target_fn,
        profile=profile,
        m=args.m,
        initial_acquisitions=args.initial_acquisitions,
        budget=args.budget,
        pool_atoms=args.pool_atoms,
        batch_size=args.batch_size,
        distance=args.distance,
        atoms_per_dim=args.atoms_per_dim,
        prune_rho=args.prune_rho,
        save_path=save_path,
        resume=resume,
        verbose=args.verbose,
    )

    if args.verbose:
        print(f"Results saved to {save_dir}")
