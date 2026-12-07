"""Ambient RKHS and the L2 limit (E3 in EXPERIMENTS.md, no BO).

    uv run python -m benchmark.studies.l2_limit --out results/jcgs2027/l2_limit

The ambient RKHS of phi(.; l0) restricted to the box is isometric to the one on the line
(Steinwart, Hush, Scovel 2006), so for RBF mixtures

    <f, g>_{H(l0)} = sum_ij a_i b_j prod_d sqrt(l_i l_j / (l0 (l_i + l_j - l0))) exp(-(x_i - y_j)^2 / (2 (l_i + l_j - l0)))

and prod_d sqrt(l0) <f, g>_{H(l0)} -> <f, g>_{L2(R^d)} / sqrt(2 pi)^d as l0 -> 0: the rescaled
RKHS geometry tends to the L2 geometry of the mixtures extended to the whole line, which
differs from L2 on the box by the mass of the atoms outside it. This script measures

(a) the relative error of the rescaled squared distances against L2 on the line (-> 0) and
    against L2 on the box (-> the truncation gap), as l0 -> 0, for d = 1, 2, 3;
(b) the GP posterior that alga.minimize builds (distances normalized on a reference set, so
    the rescaling cancels): its mean and standard deviation at held-out mixtures, under the
    RKHS geometry at l0 against the L2 one, with the same hyperparameters.
"""

import argparse
import json
import os

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from alga import gp, rkhs

BOX = (-1.0, 1.0)
LINE = (-1e3, 1e3)  # a box wide enough that no atom has mass outside: L2 on the line
L0S = np.logspace(-1, -7, 13)  # ambient squared lengthscales, the atoms' smallest is ~1e-2

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#1f1f1f", "#6b6b6b"


def mixtures(key, n, d, m=8):
    """n prior draws (n, 1, m, d) on the box, lengthscales clipped well above the l0 grid."""
    return rkhs.RBFMixture.sample(key, (n, 1, m, d), BOX, l_range=(1e-2, float(d)))


def on(f, x_range):
    return rkhs.RBFMixture(f.l, f.x, f.a, x_range, f.periodic)


def distance_errors(key, d, n=32):
    """Relative error of prod sqrt(l0) d_H(l0)^2 against L2 on the line and on the box."""
    f = mixtures(key, n, d)
    line = rkhs.pairwise_squared_distance(None, on(f, LINE))[..., 0]
    box = rkhs.pairwise_squared_distance(None, f)[..., 0]
    off = ~np.eye(n, dtype=bool)
    out = {"line": [], "box": []}
    for l0 in L0S:
        h = rkhs.pairwise_squared_distance(jnp.full(d, l0), f)[..., 0] * l0 ** (d / 2)
        out["line"].append(float(np.max(np.abs(h - line)[off] / line[off])))
        out["box"].append(float(np.median(np.abs(h - box)[off] / box[off])))
    return out


def posterior_gap(key, d=2, n=48, n_test=64):
    """Max |difference| of the standardized posterior mean and std at test mixtures, RKHS at l0
    vs L2 (line), hyperparameters fitted once on the L2 features and shared."""
    key_f, key_t, key_target = jr.split(key, 3)
    f = on(mixtures(key_f, n, d), LINE)
    t = on(mixtures(key_t, n_test, d), LINE)
    target = on(mixtures(key_target, 1, d), LINE)
    y = jnp.sqrt(rkhs.pairwise_squared_distance(None, f, target)[:, 0, 0])  # a smooth functional
    y, _, _ = gp.standardize(y)

    def features(l0):
        def scaled(a, b):
            d2 = rkhs.pairwise_squared_distance(l0, a, b)
            return d2
        train = scaled(f, None)
        scale = jnp.mean(train, axis=(0, 1), where=~jnp.eye(n, dtype=bool)[..., None]) * 6.0
        return train / scale, scaled(t, f) / scale

    F, Fq = features(None)
    h = gp.fit(F, y)
    reference = gp.Posterior.condition(h, F, y)
    mean0, var0 = jax.vmap(reference.predict)(Fq[:, :, None, :])
    out = {"mean": [], "std": []}
    for l0 in L0S:
        F, Fq = features(jnp.full(d, l0))
        post = gp.Posterior.condition(h, F, y)
        mean, var = jax.vmap(post.predict)(Fq[:, :, None, :])
        out["mean"].append(float(jnp.max(jnp.abs(mean - mean0))))
        out["std"].append(float(jnp.max(jnp.abs(jnp.sqrt(var) - jnp.sqrt(var0)))))
    return out


def figure(out_dir, results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    ax = axes[0]
    for d, color in zip((1, 2, 3), (BLUE, ORANGE, AQUA)):
        ax.plot(L0S, results["distance"][str(d)]["line"], color=color, label=f"vs L2 on the line, d={d}")
        ax.plot(L0S, results["distance"][str(d)]["box"], color=color, linestyle="--", label=f"vs L2 on the box, d={d}")
    ax.set(xscale="log", yscale="log", xlabel="ambient squared lengthscale l0", ylabel="relative error of rescaled d^2")
    ax.invert_xaxis()
    ax.legend(frameon=False, fontsize=6)
    ax = axes[1]
    ax.plot(L0S, results["posterior"]["mean"], color=BLUE, label="posterior mean")
    ax.plot(L0S, results["posterior"]["std"], color=ORANGE, label="posterior std")
    ax.set(xscale="log", yscale="log", xlabel="ambient squared lengthscale l0", ylabel="max |RKHS - L2| (standardized y)")
    ax.invert_xaxis()
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out_dir}/l2_limit.{ext}", dpi=200)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/jcgs2027/l2_limit")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    key = jr.key(0)
    results = {
        "l0": L0S.tolist(),
        "distance": {str(d): distance_errors(jr.fold_in(key, d), d) for d in (1, 2, 3)},
        "posterior": posterior_gap(jr.fold_in(key, 10)),
    }
    with open(f"{args.out}/l2_limit.json", "w") as fh:
        json.dump(results, fh, indent=1)
    figure(args.out, results)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
