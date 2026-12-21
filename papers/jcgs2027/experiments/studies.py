"""Small studies behind the paper's figures and quoted numbers, computed with the package (no BO sweep).

    uv run python -m experiments.studies draws|reach|cost --out experiments/data

draws: candidates as functions, moments of uniform and sampler draws, Monte Carlo checks of the
sampler, parameter against L2 distances. reach: how close descent from raw draws gets to a target.
cost: seconds per suggestion and the L-BFGS-B cap. experiments/paper_figures.py draws the figures.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor

from alga import acquisition, gp, rkhs, sampling, spaces
from alga.methods import FreeAtoms, Method
from alga.optimize import Optimizer
from alga.utils import DTYPE, seeded

M = 16
DOMAIN = rkhs.Domain()
KAPPAS = (0.5, 1.0, 2.0, 4.0)


def axis_grid(d: int, n: int, midpoints: bool = False) -> Float[Tensor, "*n d"]:
    """Tensor grid of [-1, 1]^d with n points per axis (cell midpoints for quadrature)."""
    if midpoints:
        axis = -1 + 2 * (torch.arange(n, dtype=DTYPE) + 0.5) / n
    else:
        axis = torch.linspace(-1, 1, n, dtype=DTYPE)
    return torch.stack(torch.meshgrid(*[axis] * d, indexing="ij"), dim=-1)


def gp_paths(
    lam: Float[Tensor, "n d"],
    x: Float[Tensor, "*g d"],
    generator: torch.Generator,
    n_features: int = 1024,
) -> Float[Tensor, "*g n"]:
    """Random-feature draws at x of unit-variance GPs of kernel exp(-|x - x'|^2 / (2 lam)), one per row of lam."""
    paths = []
    for row in lam:
        omega = torch.randn(
            n_features, len(row), generator=generator, dtype=DTYPE
        ) / torch.sqrt(row)
        phase = 2 * math.pi * torch.rand(n_features, generator=generator, dtype=DTYPE)
        weight = torch.randn(n_features, generator=generator, dtype=DTYPE)
        features = torch.cos(x @ omega.T + phase)
        paths.append(math.sqrt(2 / n_features) * features @ weight)
    return torch.stack(paths, dim=-1)


def candidate_draws(d: int, n: int, n_grid: int) -> dict[str, np.ndarray]:
    """n candidates per law on a grid: the sampler, GP paths of the same lambdas, uniform parameters."""
    x = axis_grid(d, n_grid)
    f = rkhs.RBFMixture.sample((n, M, d), DOMAIN, generator=seeded(0, d, 0))
    lam = 2 * f.l[:, 0, :]
    order = torch.argsort(torch.log(lam).sum(-1))
    space = spaces.AtomSpace(d, 1, M, DOMAIN)
    uniform = space.to_function(spaces.uniform_draw(space)(seeded(0, d, 2), n))
    arrays = dict(
        x=x,
        lam=lam[order],
        sampler=f(x)[..., order],
        gp=gp_paths(lam[order], x, seeded(0, d, 1)),
        uniform=uniform(x)[..., 0],
    )
    return {f"draws{d}_{key}": value.numpy() for key, value in arrays.items()}


def draw_moments(
    m: int, d: int, kind: str, n_draws: int = 2000, chunk: int = 100
) -> dict:
    """Variance, excess kurtosis and correlation along the first axis of draws of one law."""
    space = spaces.AtomSpace(d, 1, m, DOMAIN)
    draw = spaces.uniform_draw(space) if kind == "uniform" else spaces.prior_draw(space)
    generator = seeded(1, m, d)
    lags = torch.linspace(0, 1, 33, dtype=DTYPE)

    # points uniform in the box, and base points whose first coordinate leaves room for every lag
    points = -1 + 2 * torch.rand(256, d, generator=generator, dtype=DTYPE)
    base = -1 + 2 * torch.rand(16, d, generator=generator, dtype=DTYPE)
    base[:, 0] = -1 + torch.rand(16, generator=generator, dtype=DTYPE)
    shifted = base[:, None, :].repeat(1, len(lags), 1)
    shifted[:, :, 0] += lags

    second, fourth, products, squares = 0.0, 0.0, 0.0, 0.0
    for _ in range(n_draws // chunk):
        f = space.to_function(draw(generator, chunk))
        at_points = f(points)[..., 0]
        second += float((at_points**2).mean()) * chunk / n_draws
        fourth += float((at_points**4).mean()) * chunk / n_draws
        at_lags = f(shifted)[..., 0]
        products += (at_lags[:, :1] * at_lags).mean((0, 2)) * chunk / n_draws
        squares += (at_lags**2).mean((0, 2)) * chunk / n_draws
    correlation = (products / torch.sqrt(squares[0] * squares)).numpy()

    # equivalent lengthscale: the lag where the correlation falls to exp(-1/2), sqrt(lambda) for k_lambda
    level = math.exp(-0.5)
    below = np.nonzero(correlation < level)[0]
    length = float("nan")
    if len(below) > 0:
        j = int(below[0])
        t = (correlation[j - 1] - level) / (correlation[j - 1] - correlation[j])
        length = float(lags[j - 1] + t * (lags[j] - lags[j - 1]))
    return dict(
        m=m,
        d=d,
        kind=kind,
        variance=second,
        kurtosis=fourth / second**2 - 3,
        length=length,
        correlation=correlation.tolist(),
    )


def circle_check(n_draws: int = 4096, n_grid: int = 128) -> dict:
    """Variance and correlation against lag of sampler draws on a circle (d = 1)."""
    circle = rkhs.Domain(periodic=(True,))
    f = sampling.sample_functions((n_draws, M, 1), circle, generator=seeded(2, 0))
    x = -1 + 2 * torch.arange(n_grid, dtype=DTYPE)[:, None] / n_grid
    values = f(x)
    variance = float((values**2).mean())
    correlation = [
        float((values * torch.roll(values, -lag, 0)).mean()) / variance
        for lag in range(n_grid // 2 + 1)
    ]
    lags = (2 * np.arange(n_grid // 2 + 1) / n_grid).tolist()
    return dict(variance=variance, lags=lags, correlation=correlation, n_draws=n_draws)


def wall_check(n_draws: int = 20000, chunk: int = 2000) -> dict:
    """Var u(x) across an interval, centres in the box and spilling 2 sqrt(l) past the walls."""
    x = torch.linspace(-1, 1, 201, dtype=DTYPE)[:, None]
    out = dict(x=x[:, 0].tolist(), n_draws=n_draws)
    for pad in (False, True):
        generator = seeded(2, 1, int(pad))
        variance = torch.zeros(len(x), dtype=DTYPE)
        for _ in range(n_draws // chunk):
            f = sampling.sample_functions(
                (chunk, M, 1), DOMAIN, pad=pad, generator=generator
            )
            variance += (f(x) ** 2).mean(-1) * chunk / n_draws
        out["padded" if pad else "in_box"] = variance.tolist()
    return out


def kurtosis_check(n_draws: int = 40000, chunk: int = 2000) -> list[dict]:
    """Excess kurtosis of u(x) under the default hyperprior on products of circles."""
    rows = []
    for d in (1, 2, 3):
        torus = rkhs.Domain(periodic=(True,) * d)
        for stratify in (True, False):
            generator = seeded(2, 2, d, int(stratify))
            x = -1 + 2 * torch.rand(16, d, generator=generator, dtype=DTYPE)
            second, fourth = 0.0, 0.0
            for _ in range(n_draws // chunk):
                f = sampling.sample_functions(
                    (chunk, M, d), torus, stratify=stratify, generator=generator
                )
                values = f(x)
                second += float((values**2).mean()) * chunk / n_draws
                fourth += float((values**4).mean()) * chunk / n_draws
            rows.append(
                dict(
                    d=d,
                    stratify=stratify,
                    variance=second,
                    kurtosis=fourth / second**2 - 3,
                )
            )
    return rows


def coverage_draws(n: int = 3, n_grid: int = 400) -> dict[str, np.ndarray]:
    """Draws (d = 1) whose lambda sits at the floor of coverage 1/4, 1 and 4."""
    x = axis_grid(1, n_grid)
    at_floor = sampling.LogUniform(upper=1e-12)
    out = {"coverage_x": x[:, 0].numpy()}
    for c in (0.25, 1.0, 4.0):
        f = sampling.sample_functions(
            (n, M, 1), DOMAIN, at_floor, coverage=c, generator=seeded(3, int(4 * c))
        )
        out[f"coverage_{c}"] = f(x).numpy()
        out[f"coverage_{c}_centres"] = f.x[..., 0].numpy()
    return out


def distance_pairs(d: int = 2, n: int = 200) -> dict[str, np.ndarray]:
    """Parameter and L2 distances between sampler draws, and between each draw and a relabelled copy."""
    space = spaces.AtomSpace(d, 1, M, DOMAIN)
    lo, hi = space.lo, space.hi
    z = spaces.prior_draw(space)(seeded(4, d), n)
    f = space.to_function(z)
    rms_norm = torch.sqrt(rkhs.inner(f, f, None).mean())
    unit = (z - lo) / (hi - lo)
    pairs = torch.triu_indices(n, n, offset=1)
    l2 = torch.sqrt(rkhs.pairwise_squared_distance(None, f)[..., 0])

    # the same functions with their atoms listed in another order
    order = torch.randperm(M, generator=seeded(4, d, 1))
    relabelled = rkhs.RBFMixture(
        f.l[:, :, order], f.x[:, :, order], f.a[:, :, order], f.domain
    )
    unit_relabelled = (space.from_function(relabelled) - lo) / (hi - lo)
    p = unit.shape[-1]
    return dict(
        pairs_parameter=(torch.cdist(unit, unit)[pairs[0], pairs[1]] / math.sqrt(p)),
        pairs_l2=l2[pairs[0], pairs[1]] / rms_norm,
        relabelled_parameter=torch.linalg.norm(unit - unit_relabelled, dim=-1)
        / math.sqrt(p),
        relabelled_l2=rkhs.distance(f, relabelled, None)[:, 0] / rms_norm,
    )


def centre_shift(n: int = 101) -> dict[str, np.ndarray]:
    """L2 distance moved when one atom's centre shifts, for a narrow, a wide and a weak atom (d = 1)."""
    shift = torch.linspace(0, 1, n, dtype=DTYPE)
    l_c = float(sampling.coverage_lengthscale(M, 1, DOMAIN))
    out = {"shift": shift}
    for name, l, sds in (
        ("narrow", l_c, 1.0),
        ("wide", 16 * l_c, 1.0),
        ("weak", l_c, 0.25),
    ):
        l_ = torch.full((n, 1, 1), l, dtype=DTYPE)
        a = sds * sampling.amplitude_scale(l_, M, DOMAIN)
        start = rkhs.RBFMixture(l_, torch.full((n, 1, 1), -0.5, dtype=DTYPE), a, DOMAIN)
        moved = start.replace(x=start.x + shift[:, None, None])
        # rkhs scales L2 inner products by 1 / sqrt(2 pi); relative to the norm sqrt(W) of a unit-variance function
        l2 = (2 * math.pi) ** 0.25 * rkhs.distance(start, moved, None)
        out[f"shift_{name}"] = l2 / math.sqrt(2.0)
    return out


def draws(out: Path) -> None:
    arrays, numbers = {}, {}

    def stage(name: str, start: float) -> None:
        print(f"{name}: {time.perf_counter() - start:.0f} s", flush=True)
        np.savez(
            out / "draws.npz",
            **{k: np.asarray(v, dtype=np.float64) for k, v in arrays.items()},
        )
        (out / "draws.json").write_text(json.dumps(numbers, indent=1))

    tic = time.perf_counter()
    arrays.update(candidate_draws(1, 15, 400))
    arrays.update(candidate_draws(2, 5, 64))
    arrays.update(coverage_draws())
    stage("candidates", tic)

    tic = time.perf_counter()
    arrays.update({k: v.numpy() for k, v in distance_pairs().items()})
    arrays.update({k: v.numpy() for k, v in centre_shift().items()})
    stage("geometry", tic)

    tic = time.perf_counter()
    numbers["circle"] = circle_check()
    numbers["walls"] = wall_check()
    numbers["kurtosis"] = kurtosis_check()
    stage("checks", tic)

    numbers["moments"] = []
    for d in (1, 2, 3, 5):
        tic = time.perf_counter()
        for m in (4, 8, 16, 32, 64):
            for kind in ("uniform", "sampler"):
                numbers["moments"].append(draw_moments(m, d, kind))
        stage(f"moments d={d}", tic)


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
                    z = spaces.uniform_draw(space)(draw_generator, n_raw)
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
    from targets import TARGETS

    torch.set_num_threads(1)
    results = []
    for name in (
        "gramacylee_projection",
        "hartmann_projection",
        "michalewicz_projection",
    ):
        target = TARGETS[name]()
        optimizer = Optimizer(target.d, target.k, Method(FreeAtoms(M)), DOMAIN, seed=0)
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
    parser.add_argument("study", choices=("draws", "reach", "cost"))
    parser.add_argument("--out", default="experiments/data")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    {"draws": draws, "reach": reach, "cost": cost}[args.study](out)


if __name__ == "__main__":
    main()
