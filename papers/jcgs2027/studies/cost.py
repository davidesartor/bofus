"""Seconds per suggestion of ALGA and the effect of the L-BFGS-B iteration cap.

    uv run python -m studies.cost [--out studies/data]
"""

import argparse
import json
import time
from pathlib import Path

import torch

from alga import acquisition, gp
from alga.methods import OURS
from alga.optimize import Optimizer
from alga.targets import TARGETS
from alga.utils import DTYPE


def cap_trial(
    optimizer: Optimizer, model, best_f: float, maxiter: int, seed: int
) -> dict:
    """LogEI found and seconds spent by one acquisition maximization with L-BFGS-B capped at maxiter."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        tic = time.perf_counter()
        _, info = acquisition.suggest(
            model,
            best_f,
            lambda n: optimizer._to_unit(optimizer.draw(None, n)),
            optimizer.raw_samples,
            optimizer.num_restarts,
            maxiter=maxiter,
            n_around_best=optimizer.raw_samples,
        )
        seconds = time.perf_counter() - tic
    return dict(
        maxiter=maxiter,
        seed=seed,
        log_ei=info.log_ei,
        moved=info.moved,
        seconds=seconds,
    )


def cost(out: Path, budget: int = 256, wall: float = 900.0) -> None:
    """Seconds per suggestion of ALGA on three projection targets (one thread, until budget or
    wall seconds), then the cap trials."""
    torch.set_num_threads(1)
    results = []
    for name in (
        "gramacylee_projection",
        "hartmann_projection",
        "michalewicz_projection",
    ):
        target = TARGETS[name]()
        optimizer = Optimizer(target.d, target.k, OURS, seed=0)
        tic = time.perf_counter()
        while len(optimizer.y) < budget and time.perf_counter() - tic < wall:
            u = optimizer.ask()
            optimizer.tell(u, float(target(u)))
        entry = dict(
            target=name,
            d=target.d,
            p=len(optimizer.lo),
            evaluations=len(optimizer.y),
            fit_time=[s.fit_time for s in optimizer.steps],
            acquisition_time=[s.acquisition_time for s in optimizer.steps],
            log_ei=[s.log_ei for s in optimizer.steps],
            caps=[],
        )
        results.append(entry)
        (out / "cost.json").write_text(json.dumps(results, indent=1))
        print(
            f"{name}: {len(optimizer.y)} evaluations in {time.perf_counter() - tic:.0f} s",
            flush=True,
        )

        # both caps from the same raw samples and starts, early in the run and where it stopped
        features, n_features = optimizer.features
        kernel = optimizer.method.kernel
        for n in sorted({min(32, len(optimizer.y)), len(optimizer.y)}):
            U = optimizer._to_unit(optimizer.Z[:n])
            y = torch.tensor(optimizer.y[:n], dtype=DTYPE)
            model = gp.fit(U, y, features, n_features, kernel)
            best_f = float(torch.max(-y))
            for maxiter in (200, 2000):
                trial = cap_trial(optimizer, model, best_f, maxiter, seed=0)
                entry["caps"].append(dict(n=n, **trial))
                (out / "cost.json").write_text(json.dumps(results, indent=1))
                print(entry["caps"][-1], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("studies/data"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cost(args.out)


if __name__ == "__main__":
    main()
