"""Candidates as functions: GP paths, the sampler at the same lambdas, uniform parameters."""

import numpy as np

from figures.style import BLUE, DATA, MUTED, ORANGE, SIGNED, draw, plt


def figure():
    data = np.load(DATA / "draws.npz")
    rows = (
        ("gp", "GP paths (target)", MUTED),
        ("sampler", "ALGA prior", BLUE),
        ("uniform", "uniform parameters", ORANGE),
    )
    groups = ((0, 1, 2), (6, 7, 8), (12, 13, 14))
    maps = (0, 2, 4)
    limit_1d, limit_2d = 6.0, 3.0

    fig = plt.figure(figsize=(6.5, 3.5), layout="constrained")
    grid = fig.add_gridspec(3, 8, width_ratios=[1, 1, 1, 0.16, 1, 1, 1, 0.07])
    x = data["draws1_x"][:, 0]
    root_1d = np.sqrt(data["draws1_lam"][:, 0])
    root_2d = np.sqrt(data["draws2_lam"])
    for r, (key, label, color) in enumerate(rows):
        for c, group in enumerate(groups):
            ax = fig.add_subplot(grid[r, c])
            ax.plot(x, data[f"draws1_{key}"][:, group], color=color, lw=0.8)
            ax.set(xlim=(-1, 1), ylim=(-limit_1d, limit_1d), xticks=(-1, 0, 1))
            ax.set_yticks((-4, 0, 4))
            ax.tick_params(labelbottom=r == 2, labelleft=c == 0)
            if r == 0:
                lo, hi = root_1d[group[0]], root_1d[group[-1]]
                ax.set_title(rf"$\sqrt{{\lambda}}\in[{lo:.2f},{hi:.2f}]$", fontsize=8)
            if c == 0:
                ax.set_ylabel(label)
        for c, i in enumerate(maps):
            ax = fig.add_subplot(grid[r, 4 + c])
            image = ax.imshow(
                data[f"draws2_{key}"][:, :, i].T,
                origin="lower",
                extent=(-1, 1, -1, 1),
                cmap=SIGNED,
                vmin=-limit_2d,
                vmax=limit_2d,
                interpolation="bilinear",
                aspect="auto",
            )
            ax.set(xticks=(-1, 0, 1), yticks=(-1, 0, 1))
            ax.grid(False)
            ax.tick_params(labelbottom=r == 2, labelleft=False)
            if r == 0:
                a, b = root_2d[i]
                ax.set_title(rf"$\sqrt{{\lambda}}=({a:.2f},{b:.2f})$", fontsize=8)
    bar = fig.colorbar(image, cax=fig.add_subplot(grid[:, 7]), extend="both")
    bar.set_ticks((-3, 0, 3))
    bar.outline.set_visible(False)
    bar.ax.set_title("$u$", fontsize=8)
    numbers = dict(
        sd={
            f"d{d}_{key}": float(data[f"draws{d}_{key}"].std())
            for d in (1, 2)
            for key, _, _ in rows
        },
        max_abs={
            f"d{d}_{key}": float(np.abs(data[f"draws{d}_{key}"]).max())
            for d in (1, 2)
            for key, _, _ in rows
        },
    )
    return fig, numbers


if __name__ == "__main__":
    draw("draws", figure)
