"""Excess kurtosis against coverage, draws at three coverages, and kurtosis under the prior."""

import json

import numpy as np

from figures import closed_forms as closed
from figures.closed_forms import M, W
from figures.style import BLUE, DATA, INK, MUTED, ORANGE, draw, plt


def figure():
    data = np.load(DATA / "draws.npz")
    checks = json.loads((DATA / "draws.json").read_text())
    fig = plt.figure(figsize=(6.5, 2.5), layout="constrained")
    grid = fig.add_gridspec(3, 3, width_ratios=[1.15, 1, 1.15])
    left, right = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[:, 2])

    coverage = np.geomspace(0.1, 12, 200)
    same, distinct = closed.moment_ratios(closed.lambda_floor(M, 1, coverage), M)
    left.axhline(0, color=MUTED, lw=0.5)
    left.plot(
        coverage,
        closed.excess_kurtosis(same, distinct, M, 1, False),
        color=ORANGE,
        label="independent",
    )
    left.plot(
        coverage,
        closed.excess_kurtosis(same, distinct, M, 1, True),
        color=BLUE,
        label="Latin hypercube",
    )
    left.plot(
        coverage,
        3 / M * (M / coverage - 1),
        color=INK,
        lw=0.8,
        ls=(0, (1, 1.5)),
        label=r"$(3/m)(1/v-1)$",
    )
    left.legend(loc="upper right", handlelength=1.2, borderaxespad=0.1)
    left.set(
        xscale="log",
        xlabel="coverage $c=mv$",
        ylabel="excess kurtosis of $u(x)$",
        ylim=(-0.6, 6),
        xlim=(0.1, 12),
    )
    left.set_xticks((0.1, 1, 10), ("0.1", "1", "10"))
    left.set_title("One $\\lambda$, $d=1$, $m=16$", loc="left")

    x = data["coverage_x"]
    for r, c in enumerate((0.25, 1.0, 4.0)):
        ax = fig.add_subplot(grid[r, 1])
        ax.plot(x, data[f"coverage_{c}"][:, 0], color=BLUE, lw=1.0)
        ax.plot(
            data[f"coverage_{c}_centres"][0],
            np.full(M, -3.6),
            "|",
            color=MUTED,
            ms=4,
            mew=0.6,
            clip_on=False,
        )
        ax.set(xlim=(-1, 1), ylim=(-3.6, 3.6), yticks=(-2, 0, 2), xticks=(-1, 0, 1))
        ax.tick_params(labelbottom=r == 2)
        ax.annotate(
            f"$c={c:g}$",
            (0.985, 0.78),
            xycoords="axes fraction",
            ha="right",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0),
        )
        if r == 0:
            ax.set_title("One draw per coverage", loc="left")
        if r == 2:
            ax.set_xlabel("$x$ (ticks: centers)")

    dims = (1, 2, 3, 8)
    exact = {False: [], True: []}
    for d in dims:
        nodes = closed.log_uniform_nodes(closed.lambda_floor(M, d), closed.LAMBDA_MAX)
        for lhs in exact:
            exact[lhs].append(
                [
                    closed.excess_kurtosis(
                        *(f.mean() for f in closed.moment_ratios(nodes, M, at)),
                        M,
                        d,
                        lhs,
                    )
                    for at in (0.0, W / (2 * M))
                ]
            )
    position = np.arange(len(dims))
    right.axhline(0, color=MUTED, lw=0.5)
    for lhs, color in ((False, ORANGE), (True, BLUE)):
        low, high = np.min(exact[lhs], -1), np.max(exact[lhs], -1)
        right.vlines(
            position, low, high, color=color, lw=5, alpha=0.35, capstyle="round"
        )
        right.plot(position, (low + high) / 2, "_", color=color, ms=9, mew=1.6)
        rows = [k for k in checks["kurtosis"] if k["stratify"] == lhs]
        right.plot(
            [dims.index(k["d"]) for k in rows],
            [k["kurtosis"] for k in rows],
            "o",
            color=INK,
            ms=3,
            mec="white",
            mew=0.5,
            zorder=3,
        )
    right.annotate("independent centers", (0.95, 0.93), color=INK)
    right.annotate("Latin hypercube", (1.6, 0.05), color=INK)
    right.plot([], [], "o", color=INK, ms=3, label="package draws")
    right.plot([], [], "_", color=MUTED, ms=9, mew=1.6, label="closed form")
    right.legend(loc="center right", bbox_to_anchor=(1.0, 0.56), handletextpad=0.2)
    right.set(
        xlabel="dimension $d$",
        ylabel=r"excess kurtosis under $\pi$",
        ylim=(-0.05, 1.05),
        xlim=(-0.4, len(dims) - 0.6),
    )
    right.set_xticks(position, [str(d) for d in dims])
    right.set_title("Default prior, $m=16$", loc="left")
    numbers = dict(
        dims=dims,
        exact_independent=np.round(exact[False], 3).tolist(),
        exact_latin=np.round(exact[True], 3).tolist(),
        monte_carlo=checks["kurtosis"],
    )
    return fig, numbers


if __name__ == "__main__":
    draw("gaussianity", figure)
