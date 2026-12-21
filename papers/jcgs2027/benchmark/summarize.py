"""Collect benchmark/run.py results into one long table of best-so-far traces.

    uv run python -m benchmark.summarize --results_dir results

Writes {results_dir}/traces.parquet with one row per (target, method, seed, evaluation):
y, best (best so far), regret (best - optimum, nan if unknown), eval_time, wall_time;
and {results_dir}/runs.parquet with one row per run: status, n, final best, final regret,
area under the normalized best-so-far curve (auc, lower is better), total wall time.
Runs may have been extended to different budgets: --budget cuts every run to its first
evaluations, so methods compare at the same budget (shorter runs keep their n).

Also writes a self-contained HTML dashboard (--dashboard, benchmark/dashboard.py); --every
rebuilds everything every so many seconds while runs go on.
"""

import argparse
import datetime
import glob
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
from targets import TARGETS
from targets.projection import Projection

from benchmark import dashboard


def phase_time(r, name: str) -> np.ndarray:
    """Per evaluation, a method's step_<name> diagnostic (NaN where it has none). Methods log
    it from some evaluation to the last (after the initial design, or since a resume)."""
    values = np.full(len(r["y"]), np.nan)
    if f"step_{name}" in r.files:
        logged = r[f"step_{name}"]
        values[len(values) - len(logged) :] = logged
    return values


def load_run(path: str, budget: int | None = None) -> tuple[pd.DataFrame, dict]:
    r = np.load(path)
    y = r["y"][:budget]
    best = np.minimum.accumulate(np.where(np.isfinite(y), y, np.inf))
    optimum = float(r["optimum"])
    method_dir = os.path.basename(os.path.dirname(path))
    target = str(r["target"])
    seed = int(r["seed"])
    trace = pd.DataFrame(
        dict(
            target=target,
            method=method_dir,
            seed=seed,
            n=np.arange(1, len(y) + 1),
            design=np.arange(1, len(y) + 1) <= int(r["n_init"]),
            y=y,
            best=best,
            regret=best - optimum,
            eval_time=r["eval_time"][: len(y)],
            wall_time=r["wall_time"][: len(y)],
            **{name: phase_time(r, name)[: len(y)] for name in ("fit_time", "acquisition_time")},
        )
    )
    run = dict(
        target=target,
        method=method_dir,
        seed=seed,
        status=str(r["status"]),
        n=len(y),
        final_best=best[-1] if len(y) else np.nan,
        final_regret=best[-1] - optimum if len(y) else np.nan,
        wall_time=float(r["wall_time"][len(y) - 1]) if len(y) else np.nan,
    )
    return trace, run


def best_outputs(results_dir: str, runs: pd.DataFrame) -> dict:
    """For 1-d projection targets: the reference profile and, per method, the median seed's best candidate."""
    outputs = {}
    for target, t in runs.groupby("target"):
        make = TARGETS.get(target)
        if getattr(make, "func", None) is not Projection or make.args[1] != 1:
            continue
        projection = make()
        x = projection.x
        curves = {}
        for method, group in t.dropna(subset=["final_best"]).groupby("method"):
            seed = int(group.sort_values("final_best").iloc[(len(group) - 1) // 2]["seed"])
            r = np.load(f"{results_dir}/{target}/{method}/seed_{seed}.npz")
            best = pickle.loads(r["best"].tobytes())
            if best is None:
                continue
            i = int(r["best_index"])
            # replay check: the drawn curve must be the evaluated candidate
            replayed = projection(best)
            if not np.isclose(replayed, float(r["y"][i]), rtol=1e-6, atol=1e-9):
                print(f"warning: {target}/{method}/seed_{seed} replays to {replayed:.6g}, saved {float(r['y'][i]):.6g}")
            with torch.no_grad():
                fx = torch.tanh(best(2 * x - 1)[:, 0])
            curves[method] = dict(seed=seed, y=float(r["y"][i]), f=fx.double().numpy().round(5).tolist())
        outputs[target] = dict(
            x=x[:, 0].double().numpy().round(5).tolist(),
            reference=projection.y.double().numpy().round(5).tolist(),
            curves=curves,
        )
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--budget", type=int, default=None, help="cut every run to this many evaluations")
    parser.add_argument("--dashboard", default="dashboard.html", help="'' for none")
    parser.add_argument("--every", type=float, default=None, help="seconds between rebuilds")
    args = parser.parse_args()
    while True:
        summarize(args)
        if args.every is None:
            return
        time.sleep(args.every)


def summarize(args) -> None:
    paths = sorted(glob.glob(f"{args.results_dir}/*/*/seed_*.npz"))
    traces, runs = zip(*(load_run(p, args.budget) for p in paths)) if paths else ((), ())
    traces = pd.concat(traces, ignore_index=True) if traces else pd.DataFrame()
    runs = pd.DataFrame(list(runs))
    if len(runs):
        # auc of the best-so-far curve, min-max normalized per target across all runs
        lo = traces.groupby("target")["best"].transform("min")
        hi = traces.groupby("target")["y"].transform(lambda y: np.nanmax(np.where(np.isfinite(y), y, np.nan)))
        traces["best_normalized"] = (traces["best"] - lo) / (hi - lo).replace(0, np.nan)
        auc = traces.groupby(["target", "method", "seed"])["best_normalized"].mean()
        runs = runs.join(auc.rename("auc"), on=["target", "method", "seed"])
    traces.to_parquet(f"{args.results_dir}/traces.parquet")
    runs.to_parquet(f"{args.results_dir}/runs.parquet")
    print(f"{len(runs)} runs, {len(traces)} evaluations -> {args.results_dir}")
    if args.dashboard and len(runs):
        stamp = datetime.datetime.now().isoformat(timespec="minutes")
        outputs = best_outputs(args.results_dir, runs)
        dashboard.write(args.dashboard, traces, runs, stamp, refresh=args.every, outputs=outputs)
    if len(runs):
        print(runs.groupby(["target", "method"])[["final_best", "auc"]].median().to_string())


if __name__ == "__main__":
    main()
