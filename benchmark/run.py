"""Run one (method, target, seed) through the shared evaluation harness.

    uv run python -m benchmark.run --config ours_l2 --target gramacylee_ridge --seed 0
    uv run python -m benchmark.run --method vien --target ackley_ridge --seed 3 --hparams '{"m": 8}'

Results go to {results_dir}/{target}/{method}{tag}/seed_{seed}.npz with the observed values,
times, problem description and hyperparameters; complete runs are skipped.
"""

import argparse
import json
import os
import traceback

import jax

jax.config.update("jax_enable_x64", True)
import jax.random as jr
import numpy as np

from benchmark import BudgetExhausted, Oracle, get_method, make_problem
from benchmark.configs import CONFIGS


def evaluate(method: str, target: str, seed: int, budget: int, n_init: int, hparams: dict):
    problem, target_fn = make_problem(target, budget, n_init)
    oracle = Oracle(problem, target_fn)
    status = "complete"
    try:
        get_method(method)(jr.key(seed), oracle, problem, **hparams)
        if oracle.remaining > 0:
            status = "returned early"  # a method that stops before the budget is suspicious
    except BudgetExhausted:
        pass
    except Exception:
        status = "failed"
        traceback.print_exc()
    return problem, oracle, status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="named configuration from benchmark.configs")
    parser.add_argument("--method", help="method name, when not using --config")
    parser.add_argument("--target", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--n_init", type=int, default=8)
    parser.add_argument("--hparams", default="{}", help="JSON dict of method keyword arguments")
    parser.add_argument("--tag", default="", help="suffix for the method folder, e.g. _m16")
    parser.add_argument("--results_dir", default="results/jcgs2027")
    args = parser.parse_args()

    if args.config is not None:
        args.method, preset = CONFIGS[args.config]
        args.hparams = json.dumps({**preset, **json.loads(args.hparams)})
        args.tag = args.tag or args.config.removeprefix(args.method)
    if args.method is None:
        parser.error("give --config or --method")

    save_dir = f"{args.results_dir}/{args.target}/{args.method}{args.tag}"
    save_path = f"{save_dir}/seed_{args.seed}.npz"
    if os.path.exists(save_path) and str(np.load(save_path)["status"]) == "complete":
        print(f"already complete: {save_path}")
        return

    hparams = json.loads(args.hparams)
    problem, oracle, status = evaluate(
        args.method, args.target, args.seed, args.budget, args.n_init, hparams
    )
    os.makedirs(save_dir, exist_ok=True)
    np.savez(
        save_path,
        y=np.asarray(oracle.ys),
        eval_time=np.asarray(oracle.eval_times),
        wall_time=np.asarray(oracle.wall_times),
        optimum=np.nan if problem.optimum is None else problem.optimum,
        status=status,
        method=args.method,
        target=args.target,
        seed=args.seed,
        hparams=json.dumps(hparams),
    )
    print(f"{status}: {oracle.n} evaluations, best {oracle.best:.6g} -> {save_path}")


if __name__ == "__main__":
    main()
