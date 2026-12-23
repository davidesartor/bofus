"""Package draws against the closed forms: circle covariance, amplitude tilt, wall variance."""

import json

import numpy as np
from scipy.special import erf

from figures import closed_forms as closed
from figures.closed_forms import M, W, box_energy
from figures.style import (
    BLUE,
    DATA,
    INK,
    LIGHT_BLUE,
    MUTED,
    NAVY,
    ORANGE,
    REFERENCE,
    draw,
    plt,
)


def figure():
    checks = json.loads((DATA / "draws.json").read_text())
    fig, (left, middle, right) = plt.subplots(
        1, 3, figsize=(6.5, 2.3), layout="constrained"
    )
    nodes = closed.log_uniform_nodes(closed.lambda_floor(M, 1), closed.LAMBDA_MAX)

    circle = checks["circle"]
    lag = np.linspace(0, 1, 201)
    target = closed.wrapped_correlation(lag, nodes).mean(-1)
    left.plot(lag, target, color=REFERENCE, lw=3.0, solid_capstyle="round")
    left.plot(
        circle["lags"][::4],
        circle["correlation"][::4],
        "o",
        color=BLUE,
        ms=3.5,
        mec="white",
        mew=0.5,
    )
    left.annotate(r"target $\mathrm{E}_\pi[k_\lambda]$", (0.42, 0.42), color=INK)
    left.annotate(f"{circle['n_draws']} draws", (0.12, 0.16), color=INK)
    left.set(xlabel="lag $|x-x'|$", ylabel="correlation", ylim=(0, 1.02), xlim=(0, 1))
    left.set_title("Circle, $d=1$", loc="left")
    at_lags = closed.wrapped_correlation(np.array(circle["lags"]), nodes).mean(-1)

    for d, color in ((1, LIGHT_BLUE), (3, BLUE), (8, NAVY)):
        lam = closed.log_uniform_nodes(closed.lambda_floor(M, d), closed.LAMBDA_MAX)
        rho = closed.wrapped_correlation(lag, lam)
        tilt = closed.circle_energy(lam / 2)
        middle.plot(lag, rho.mean(-1) ** d, color=color)
        middle.plot(
            lag,
            ((rho * tilt).sum(-1) / tilt.sum()) ** d,
            color=color,
            ls=(0, (3, 1.5)),
            lw=1.2,
        )
        middle.annotate(
            f"$d={d}$",
            (1, rho.mean(-1)[-1] ** d),
            (3, {1: -4, 3: 5, 8: -1}[d]),
            textcoords="offset points",
            va="center",
            annotation_clip=False,
        )
    middle.plot([], [], color=MUTED, label=r"variance $1/(m\,e(\ell))$")
    middle.plot(
        [], [], color=MUTED, ls=(0, (3, 1.5)), lw=1.2, label="one law for all widths"
    )
    middle.legend(loc="lower left", handlelength=1.8, borderaxespad=0.1)
    middle.set(xlabel="lag per coordinate", ylim=(-0.12, 1.02), xlim=(0, 1.2))
    middle.set_xticks((0, 0.25, 0.5, 0.75, 1))
    middle.set_yticks((0, 0.2, 0.4, 0.6, 0.8, 1))
    middle.set_title("Diagonal of a torus (closed form)", loc="left")

    walls = checks["walls"]
    x = np.array(walls["x"])
    s = np.sqrt(nodes[:, None] / 2)
    inside = 0.5 * (erf((1 - x) / s) - erf((-1 - x) / s))
    padded = 0.5 * (erf((1 + 2 * s - x) / s) - erf((-1 - 2 * s - x) / s))
    exact = dict(
        in_box=(np.sqrt(np.pi) * s / W * inside / box_energy(s**2)).mean(0),
        padded=padded.mean(0),
    )
    right.axhline(1, color=MUTED, lw=0.5)
    for key, color, label in (
        ("in_box", BLUE, "centers in the box (used)"),
        ("padded", ORANGE, r"centers up to $2\sqrt{\ell}$ outside"),
    ):
        right.plot(x, exact[key], color=REFERENCE, lw=3.0, solid_capstyle="round")
        right.plot(x, walls[key], color=color, lw=1.0, label=label)
    right.legend(loc="lower center", handlelength=1.4)
    right.set(
        xlabel="$x$", ylabel=r"$\mathrm{Var}\,u(x)$", ylim=(0.4, 1.3), xlim=(-1, 1)
    )
    right.set_title("Interval, $d=1$", loc="left")
    numbers = dict(
        circle_variance=circle["variance"],
        circle_max_error=float(np.abs(np.array(circle["correlation"]) - at_lags).max()),
        circle_draws=circle["n_draws"],
        wall_draws=walls["n_draws"],
        wall_max_error={
            k: float(np.abs(np.array(walls[k]) - exact[k]).max()) for k in exact
        },
        at_wall={k: float(exact[k][0]) for k in exact},
        at_centre={k: float(exact[k][100]) for k in exact},
    )
    return fig, numbers


if __name__ == "__main__":
    draw("samplercheck", figure)
