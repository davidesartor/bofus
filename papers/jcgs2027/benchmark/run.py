"""Run one (method, target, seed) through the shared evaluation harness.

    uv run python -m benchmark.run --method ours --target Pendulum-v1 --seed 0 --budget 64

Methods are named in benchmark/methods/__init__.py (METHODS), targets in
alga.targets.TARGETS. Results go to {results_dir}/{target}/{method}/seed_{seed}.npz
with the observed values, times, the target's optimum, the candidates (l, x, a of RBF mixtures),
the method's settings, the best candidate, per-step diagnostics (step_*) and one record per
launch of the run (segments: machine, versions, git, Slurm ids, first evaluation, peak memory).

Runs resume and extend: the file is checkpointed every minute while a run is live (status
partial), and a saved run that stopped short of --budget (killed, or complete at a smaller
budget) is handed to the method (see benchmark.Oracle.resume): ours and the BO baselines
retell it and continue, cmaes and random search start over. SIGTERM (Slurm's time limit or
preemption) saves the run as partial. Runs complete at --budget or more are skipped; failed
runs start over.
"""

import argparse
import datetime
import json
import os
import pickle
import platform
import resource
import signal
import socket
import subprocess
import sys
import traceback
from importlib import metadata

import numpy as np
import torch
from alga import rkhs
from alga.targets import TARGETS

from benchmark import X_RANGE, BudgetExhausted, Oracle
from benchmark.methods import METHODS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--target", required=True, choices=sorted(TARGETS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget", type=int, default=256)
    parser.add_argument("--n_init", type=int, default=8)
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--checkpoint_every", type=float, default=60.0, help="seconds")
    args = parser.parse_args()

    save_path = f"{args.results_dir}/{args.target}/{args.method}/seed_{args.seed}.npz"
    saved = np.load(save_path) if os.path.exists(save_path) else None
    if saved is not None and done(saved, args.budget):
        print(f"already complete: {save_path}")
        return
    target = TARGETS[args.target]()
    optimum = getattr(target, "optimum", None)
    # continue a saved run (killed, or complete at a smaller budget); failed runs start over
    history = None
    if saved is not None and str(saved["status"]) != "failed":
        if int(saved["n_init"]) != args.n_init:
            raise ValueError(f"{save_path} was run with n_init={int(saved['n_init'])}, not {args.n_init}")
        history = load_history(saved, rkhs.Domain(*X_RANGE, getattr(target, "periodic", None)))

    save = lambda status: save_run(save_path, oracle, status, args, optimum)  # noqa: E731
    oracle = Oracle(
        target, args.budget, args.n_init, history, lambda: save("partial"), args.checkpoint_every, context()
    )
    status = "complete"
    signal.signal(signal.SIGTERM, terminate)
    try:
        METHODS[args.method](args.seed, oracle)
        if oracle.remaining > 0:
            raise RuntimeError(f"{args.method} returned after {oracle.n} of {args.budget} evaluations")
    except BudgetExhausted:
        pass
    except Terminated:
        status = "partial"
    except Exception:
        status = "failed"
        traceback.print_exc()
    save(status)
    resumed = oracle.segments[-1]["first"]
    print(f"{status}: {oracle.n} evaluations ({resumed} resumed), best {oracle.best:.6g} -> {save_path}")


class Terminated(BaseException):
    """SIGTERM, raised past the methods' own exception handlers."""


def terminate(signum, frame):
    raise Terminated


def done(saved, budget: int) -> bool:
    """Whether a saved run needs nothing more for this budget."""
    return str(saved["status"]) == "complete" and len(saved["y"]) >= budget


def load_history(saved, domain: rkhs.Domain) -> dict:
    """What Oracle.resume hands back: the saved candidates as RBF mixtures on the domain
    (None for methods whose candidates are not, e.g. ffbo, which retells its diagnostics)."""
    n = len(saved["y"])
    candidates = [None] * n
    if "candidate_a" in saved:
        mixtures = rkhs.RBFMixture(*(torch.from_numpy(saved[f"candidate_{v}"]) for v in "lxa"), domain)
        candidates = [mixtures[i] for i in range(n)]
    return dict(
        candidates=candidates,
        y=saved["y"],
        eval_time=saved["eval_time"],
        wall_time=saved["wall_time"],
        diagnostics={k[len("step_") :]: list(saved[k]) for k in saved.files if k.startswith("step_")},
        segments=json.loads(str(saved["segments"])),
    )


VERSIONS = ["alga-fbo", "numpy", "gymnasium", "mujoco", "torch", "botorch", "gpytorch", "ax-platform", "cma"]
ENVIRONMENT = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION"]


def context() -> dict:
    """Where and with what this launch of the run happens."""

    def version(package):
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return None

    def git(*cmd):
        try:
            return subprocess.run(["git", *cmd], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    cpu = ""
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            cpu = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), "")
    return dict(
        start=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        host=socket.gethostname(),
        cpu=cpu or platform.processor(),
        cores=os.cpu_count(),
        git=git("rev-parse", "HEAD"),
        git_dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
        python=sys.version.split()[0],
        versions={p: version(p) for p in VERSIONS},
        environment={v: os.environ.get(v) for v in ENVIRONMENT},
    )


def settings(method: str) -> dict:
    """The method's fixed settings: a variant's partial keywords (defaults are in its run)."""
    return dict(getattr(METHODS[method], "keywords", {}))


def save_run(path: str, oracle: Oracle, status: str, args, optimum) -> None:
    """Write atomically, so a run killed while saving keeps its last checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # peak memory of this launch so far, in MB (ru_maxrss is in kB on Linux)
    oracle.segments[-1]["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    best = oracle.best_index
    steps = {f"step_{name}": np.stack(v) for name, v in oracle.diagnostics.items()}
    candidates = {}
    mixtures = all(isinstance(u, rkhs.RBFMixture) for u in oracle.candidates)
    if oracle.candidates and mixtures and len({u.a.shape for u in oracle.candidates}) == 1:
        stacked = [torch.stack([getattr(u, v) for u in oracle.candidates]) for v in "lxa"]
        candidates = {f"candidate_{v}": t.numpy() for v, t in zip("lxa", stacked)}
    tmp = f"{path}.tmp.npz"
    np.savez(
        tmp,
        y=np.asarray(oracle.ys),
        eval_time=np.asarray(oracle.eval_times),
        wall_time=np.asarray(oracle.wall_times),
        optimum=np.nan if optimum is None else optimum,
        status=status,
        method=args.method,
        target=args.target,
        seed=args.seed,
        budget=args.budget,
        n_init=args.n_init,
        settings=json.dumps(settings(args.method)),
        segments=json.dumps(oracle.segments),
        best_index=-1 if best is None else best,
        best=np.frombuffer(pickle.dumps(None if best is None else oracle.candidates[best]), dtype=np.uint8),
        **candidates,
        **steps,
    )
    os.replace(tmp, path)


if __name__ == "__main__":
    main()
