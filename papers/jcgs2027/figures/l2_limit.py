"""Ambient RKHS against L2 as l0 -> 0: distances (line and box) and the surrogate posterior."""

import json

import numpy as np

from figures.style import BLUE, DATA, LIGHT_BLUE, MUTED, NAVY, draw, plt


def figure():
    results = json.loads((DATA / "l2_limit.json").read_text())
    l0 = np.array(results["l0"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.4), layout="constrained")
    dashes = (0, (3, 1.5))
    for d, color in (("1", LIGHT_BLUE), ("2", BLUE), ("3", NAVY)):
        errors = results["distance"][d]
        left.plot(l0, errors["line"], color=color, label=f"$d={d}$")
        left.plot(l0, errors["box"], color=color, ls=dashes, lw=1.2)
    left.plot([], [], color=MUTED, label=r"against $L^2(\mathbb{R}^d)$")
    left.plot([], [], color=MUTED, ls=dashes, lw=1.2, label="against $L^2$ on the box")
    left.legend(loc="lower left", handlelength=1.8, labelspacing=0.25)
    left.set(
        xscale="log",
        yscale="log",
        xlabel=r"ambient squared lengthscale $\ell_0$",
        ylabel="relative error of the squared distance",
    )
    left.invert_xaxis()
    left.set_title("Distances", loc="left")

    right.plot(l0, results["posterior"]["mean"], color=BLUE, label="posterior mean")
    right.plot(
        l0,
        results["posterior"]["std"],
        color=NAVY,
        ls=dashes,
        lw=1.2,
        label="posterior standard deviation",
    )
    right.legend(loc="lower left", handlelength=1.8, labelspacing=0.25)
    right.set(
        xscale="log",
        yscale="log",
        xlabel=r"ambient squared lengthscale $\ell_0$",
        ylabel="largest gap to the $L^2$ surrogate",
    )
    right.invert_xaxis()
    right.set_title("Surrogate posterior, $d=2$", loc="left")
    numbers = dict(
        l0=l0.tolist(),
        distance=results["distance"],
        posterior=results["posterior"],
    )
    return fig, numbers


if __name__ == "__main__":
    draw("l2_limit", figure)
