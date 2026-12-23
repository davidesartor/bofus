"""How close descent from raw draws gets to a target: uniform parameters against the sampler.

    uv run python -m studies.reach [--out studies/data]
"""

import argparse
import json
import time
from pathlib import Path

import torch
from jaxtyping import Float
from torch import Tensor

from alga import sampling, spaces
from alga.utils import DTYPE, seeded
from studies.sampler import DOMAIN, M, axis_grid, gp_paths

KAPPAS = (0.5, 1.0, 2.0, 4.0)


def descend(
    space: spaces.AtomSpace,
    start: Float[Tensor, "p"],
    x: Float[Tensor, "g d"],
    target: Float[Tensor, "g"],
    maxiter: int,
) -> float:
    """Relative L2 error to the target after L-BFGS from start, inside the parameter box."""
    lo, hi = space.lo, space.hi
    unit = ((start - lo) / (hi - lo)).clamp(1e-6, 1 - 1e-6)
    w = torch.logit(unit).requires_grad_(True)
    norm2 = (target**2).sum()

    def squared_error() -> Tensor:
        values = space.to_function(lo + (hi - lo) * torch.sigmoid(w))(x)[..., 0]
        return ((values - target) ** 2).sum() / norm2

    optimizer = torch.optim.LBFGS(
        [w], max_iter=maxiter, history_size=20, line_search_fn="strong_wolfe"
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = squared_error()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return float(torch.sqrt(squared_error()))


def reach(
    out: Path,
    n_targets: int = 32,
    n_raw: int = 64,
    n_starts: int = 3,
    maxiter: int = 300,
) -> None:
    """Coverage gap of raw draws and error after descent from the best ones, per law and widening."""
    rows = []
    settings = [("uniform", 1.0)] + [("sampler", kappa) for kappa in KAPPAS]
    for d, n_grid in ((1, 256), (2, 48), (3, 16)):
        x = axis_grid(d, n_grid, midpoints=True).reshape(-1, d)
        space = spaces.AtomSpace(d, 1, M, DOMAIN)
        lo, hi = space.lo, space.hi

        # targets: GP paths with lambda log-uniform from a quarter of the floor to the box scale
        generator = seeded(5, d)
        floor = sampling.lambda_floor(M, d, DOMAIN) / 4
        upper = sampling.widths(d, DOMAIN) ** 2 / 4
        u = torch.rand(n_targets, d, generator=generator, dtype=DTYPE)
        lam = floor * (upper / floor) ** u
        targets = gp_paths(lam, x, generator)

        for kind, kappa in settings:
            tic = time.perf_counter()
            for t in range(n_targets):
                # common random numbers: kappa only rescales the same draws
                draw_generator = seeded(5, d, t)
                if kind == "uniform":
                    z = spaces.Uniform().build(space)(draw_generator, n_raw)
                else:
                    f = sampling.sample_functions(
                        (n_raw, 1, M, d), DOMAIN, kappa=kappa, generator=draw_generator
                    )
                    z = torch.clamp(space.from_function(f), lo, hi)
                target = targets[:, t]
                values = space.to_function(z)(x)[..., 0]
                cos2 = (values * target[:, None]).sum(0) ** 2 / (
                    (values**2).sum(0) * (target**2).sum()
                )
                raw_error = ((values - target[:, None]) ** 2).sum(0)
                best = torch.topk(-raw_error, n_starts).indices
                final = min(descend(space, z[i], x, target, maxiter) for i in best)
                rows.append(
                    dict(
                        d=d,
                        kind=kind,
                        kappa=kappa,
                        target=t,
                        representable=bool(torch.all(lam[t] >= 4 * floor)),
                        coverage_gap=float(1 - cos2.max()),
                        raw=float(torch.sqrt(raw_error.min() / (target**2).sum())),
                        final=final,
                    )
                )
            print(
                f"reach d={d} {kind} kappa={kappa}: {time.perf_counter() - tic:.0f} s",
                flush=True,
            )
            (out / "reach.json").write_text(json.dumps(rows, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("studies/data"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reach(args.out)


if __name__ == "__main__":
    main()
