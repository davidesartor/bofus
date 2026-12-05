"""Run one (method, target, seed) through the shared evaluation harness.

    uv run python -m benchmark.run --method ours_l2 --target gramacylee_ridge --seed 0

Methods are named in benchmark/methods/__init__.py (METHODS), targets in
benchmark/targets/__init__.py (TARGETS). Results go to {results_dir}/{target}/{method}/seed_{seed}.npz
with the observed values, times and the target's optimum; complete runs are skipped.
"""

import argparse
import os
import traceback

import jax

jax.config.update("jax_enable_x64", True)
import jax.random as jr
import numpy as np

from benchmark import BudgetExhausted, Oracle
from benchmark.methods import METHODS
from benchmark.targets import TARGETS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--target", required=True, choices=sorted(TARGETS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--n_init", type=int, default=8)
    parser.add_argument("--results_dir", default="results/jcgs2027")
    args = parser.parse_args()

    save_dir = f"{args.results_dir}/{args.target}/{args.method}"
    save_path = f"{save_dir}/seed_{args.seed}.npz"
    if os.path.exists(save_path) and str(np.load(save_path)["status"]) == "complete":
        print(f"already complete: {save_path}")
        return

    target = TARGETS[args.target]()
    oracle = Oracle(target, args.budget, args.n_init)
    status = "complete"
    try:
        METHODS[args.method](jr.key(args.seed), oracle)
        if oracle.remaining > 0:
            status = "returned early"  # a method that stops before the budget is suspicious
    except BudgetExhausted:
        pass
    except Exception:
        status = "failed"
        traceback.print_exc()

    optimum = getattr(target, "optimum", None)
    os.makedirs(save_dir, exist_ok=True)
    np.savez(
        save_path,
        y=np.asarray(oracle.ys),
        eval_time=np.asarray(oracle.eval_times),
        wall_time=np.asarray(oracle.wall_times),
        optimum=np.nan if optimum is None else optimum,
        status=status,
        method=args.method,
        target=args.target,
        seed=args.seed,
    )
    print(f"{status}: {oracle.n} evaluations, best {oracle.best:.6g} -> {save_path}")


if __name__ == "__main__":
    main()
