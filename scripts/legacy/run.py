import argparse
import os
from functools import partial

import numpy as np

from jaxtyping import Array, Float, Scalar
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.random as jr

from bofus import gp, kernels, rkhs, acquisition
from benchmark.targets import (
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


import bofus  # noqa: E402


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
        "--fixed_l",
        type=float,
        default=None,
        help="share this squared lengthscale across atoms (non-adaptive ablation)",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--results_dir", default="results/neurips")
    args = parser.parse_args()

    target_fn = target_fns[args.target_fn]()
    profile = profiles_options[args.profile]

    method = "adaptive" if args.fixed_l is None else f"fixed_l{args.fixed_l:g}"
    method = f"ours_{args.distance}_{method}"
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
            fs = rkhs.RBFMixture(*(jnp.asarray(checkpoint[z]) for z in "lxa"))
            resume = fs, jnp.asarray(checkpoint["y"])
            print(f"resuming from {len(checkpoint['y'])} acquisitions: {save_path}")

    optimum = getattr(target_fn, "optimum", None)
    optimum = np.nan if optimum is None else optimum

    def checkpoint(n, fs, ys, every=8):
        """Save every few acquisitions so long runs are inspectable mid-flight."""
        if n % every == 0 or n == args.budget:
            np.savez(save_path, l=fs.l[:n], x=fs.x[:n], a=fs.a[:n], y=ys[:n], optimum=optimum)

    bofus.minimize(
        target_fn,
        target_fn.d,
        target_fn.k,
        args.budget,
        n_init=args.initial_acquisitions,
        m=args.m,
        periodic=getattr(target_fn, "periodic", None),
        profile=profile,
        distance=args.distance,
        fixed_l=args.fixed_l,
        batch_size=args.batch_size,
        include_zero=hasattr(target_fn, "env_id"),
        seed=args.seed,
        resume=resume,
        callback=checkpoint,
        verbose=args.verbose,
    )

    if args.verbose:
        print(f"Results saved to {save_dir}")
