"""Ambient RKHS and the L2 limit (E3 in the paper appendix, no BO).

    uv run python -m experiments.l2_limit --out results/l2_limit

The ambient RKHS of phi(.; l0) restricted to the box is isometric to the one on the line
(Steinwart, Hush, Scovel 2006), so for RBF mixtures

    <f, g>_{H(l0)} = sum_ij a_i b_j prod_d sqrt(l_i l_j / (l0 (l_i + l_j - l0))) exp(-(x_i - y_j)^2 / (2 (l_i + l_j - l0)))

and prod_d sqrt(l0) <f, g>_{H(l0)} -> <f, g>_{L2(R^d)} / sqrt(2 pi)^d as l0 -> 0: the rescaled
RKHS geometry tends to the L2 geometry of the mixtures extended to the whole line, which
differs from L2 on the box by the mass of the atoms outside it. This script measures

(a) the relative error of the rescaled squared distances against L2 on the line (-> 0) and
    against L2 on the box (-> the truncation gap), as l0 -> 0, for d = 1, 2, 3;
(b) a SingleTaskGP on the distances, as alga.spaces.distance_features builds it (distances normalized on the
    training set, so the rescaling cancels): its mean and standard deviation at held-out
    mixtures, under the RKHS geometry at l0 against the L2 one, with the same hyperparameters.
"""

import argparse
import json
import os

import numpy as np
import torch
from botorch.models import SingleTaskGP

from alga import gp, rkhs
from alga.utils import seeded

torch.set_default_dtype(torch.float64)

BOX = (-1.0, 1.0)
LINE = (-1e3, 1e3)  # a box wide enough that no atom has mass outside: L2 on the line
L0S = np.logspace(-2, -7, 11)  # ambient squared lengthscales, the atoms' smallest is ~1e-2



def mixtures(generator: torch.Generator, n: int, d: int, m: int = 16) -> rkhs.RBFMixture:
    """n prior draws (n, 1, m, d) on the box, lengthscales clipped well above the l0 grid."""
    return rkhs.RBFMixture.sample((n, 1, m, d), rkhs.Domain(*BOX), l_range=(1e-2, float(d)), generator=generator)


def on(f: rkhs.RBFMixture, x_range: tuple[float, float]) -> rkhs.RBFMixture:
    return f.replace(domain=rkhs.Domain(*x_range))


@torch.no_grad()
def distance_errors(generator: torch.Generator, d: int, n: int = 32) -> dict[str, list[float]]:
    """Relative error of prod sqrt(l0) d_H(l0)^2 against L2 on the line and on the box."""
    f = mixtures(generator, n, d)
    line = rkhs.pairwise_squared_distance(None, on(f, LINE))[..., 0].numpy()
    box = rkhs.pairwise_squared_distance(None, f)[..., 0].numpy()
    off = ~np.eye(n, dtype=bool)
    out = {"line": [], "box": []}
    for l0 in L0S:
        h = rkhs.pairwise_squared_distance(torch.full((d,), l0), f)[..., 0].numpy() * l0 ** (d / 2)
        out["line"].append(float(np.max(np.abs(h - line)[off] / line[off])))
        out["box"].append(float(np.median(np.abs(h - box)[off] / box[off])))
    return out


def posterior_gap(entropy: int, d: int = 2, n: int = 48, n_test: int = 64) -> dict[str, list[float]]:
    """Max |difference| of the standardized posterior mean and std at test mixtures, RKHS at l0
    vs L2 (line), hyperparameters fitted once on the L2 features and shared."""
    f = on(mixtures(seeded(0, entropy, 0), n, d), LINE)
    t = on(mixtures(seeded(0, entropy, 1), n_test, d), LINE)
    target = on(mixtures(seeded(0, entropy, 2), 1, d), LINE)
    with torch.no_grad():
        y = torch.sqrt(rkhs.pairwise_squared_distance(None, f, target)[:, 0, 0])  # a smooth functional
    y = (y - y.mean()) / y.std()
    both = rkhs.RBFMixture.cat([f, t])
    train, test = torch.arange(n, dtype=torch.float64)[:, None], torch.arange(n, n + n_test, dtype=torch.float64)[:, None]

    def features(l0: torch.Tensor | None) -> gp.Features:
        """Squared distances looked up by function index, normalized on the training block."""
        with torch.no_grad():
            d2 = rkhs.pairwise_squared_distance(l0, both)
        off = ~torch.eye(n, dtype=torch.bool)
        d2 = d2 / (d2[:n, :n][off].mean() * 6.0)
        return lambda x1, x2: d2[x1[..., :, None, 0].long(), x2[..., None, :, 0].long()]

    def predict(model: SingleTaskGP) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            posterior = model.posterior(test)
        return posterior.mean[:, 0], posterior.variance[:, 0].sqrt()

    reference = gp.fit(train, y, features(None), 1)
    mean0, std0 = predict(reference)
    out = {"mean": [], "std": []}
    for l0 in L0S:
        model = SingleTaskGP(train, -y[:, None], covar_module=gp.DistanceKernel(features(torch.full((d,), l0)), 1))
        model.load_state_dict(reference.state_dict())
        model.eval()
        mean, std = predict(model)
        out["mean"].append(float(torch.max(torch.abs(mean - mean0))))
        out["std"].append(float(torch.max(torch.abs(std - std0))))
    return out


def figure(out_dir, results):
    from experiments.sampler_study import BLUE, MUTED, ORANGE, plt, style

    style()
    dashes = (0, (3, 1.5))
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.2, 2.4), layout="constrained")

    # one blue per dimension, light to dark; the line style tells the reference geometry
    for d, color in zip((1, 2, 3), ("#8fbdf0", "#257de0", "#0d3d7a")):
        errors = results["distance"][str(d)]
        left.plot(L0S, errors["line"], color=color)
        left.plot(L0S, errors["box"], color=color, ls=dashes, lw=1.2)
        left.annotate(f"$d={d}$", (L0S[-1], errors["box"][-1]), (4, 0), textcoords="offset points", va="center")
    left.plot([], [], color=MUTED, label=r"against $L^2(\mathbf{R}^d)$")
    left.plot([], [], color=MUTED, ls=dashes, lw=1.2, label="against $L^2$ on the box")
    left.set(xscale="log", yscale="log", ylabel="relative error of the squared distance")
    left.set_title("Distances", loc="left")
    left.legend(loc="lower left", handlelength=1.8)

    right.plot(L0S, results["posterior"]["mean"], color=BLUE, label="posterior mean")
    right.plot(L0S, results["posterior"]["std"], color=ORANGE, ls=dashes, label="posterior standard deviation")
    right.set(xscale="log", yscale="log", ylabel="largest difference")
    right.set_title("Surrogate", loc="left")
    right.legend(loc="lower left", handlelength=1.8)

    for ax in (left, right):
        ax.set_xlabel(r"ambient squared lengthscale $\ell_0$")
        ax.invert_xaxis()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_dir}/l2_limit.{ext}", dpi=200)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/l2_limit")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    results = {
        "l0": L0S.tolist(),
        "distance": {str(d): distance_errors(seeded(0, d), d) for d in (1, 2, 3)},
        "posterior": posterior_gap(10),
    }
    with open(f"{args.out}/l2_limit.json", "w") as fh:
        json.dump(results, fh, indent=1)
    figure(args.out, results)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
