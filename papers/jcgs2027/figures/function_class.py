"""One target, sixteen atoms: gridded with a shared lengthscale against free atoms."""

import numpy as np
from jaxtyping import Float
from scipy.optimize import least_squares, lsq_linear

from figures.closed_forms import M, W, box_energy
from figures.style import BLUE, LIGHT_BLUE, LIGHT_ORANGE, ORANGE, REFERENCE, draw, plt

L_RANGE = (1e-3, 1.0)
AMPLITUDE_SDS = 4.0
RIDGE = 1e-4


def atom_values(
    x: Float[np.ndarray, "G"], c: Float[np.ndarray, "m"], l: Float[np.ndarray, "m"]
) -> Float[np.ndarray, "G m"]:
    """Atoms exp(-(x - c)^2 / 2l) scaled to one prior standard deviation of amplitude."""
    scale = 1 / np.sqrt(len(c) * box_energy(l))
    return scale * np.exp(-((x[:, None] - c) ** 2) / (2 * l))


def two_scale_target(x: Float[np.ndarray, "G"]) -> Float[np.ndarray, "G"]:
    """A slow wave with one narrow Gaussian peak: no finite RBF mixture matches it."""
    return 0.6 * np.sin(2.5 * x + 0.4) + np.exp(-((x - 0.5) ** 2) / (2 * 0.005))


def fit_fixed_grid(x, target, m: int = M):
    """Best amplitudes on m gridded atoms of one lengthscale, the lengthscale searched on a grid."""
    c = -1 + W * (np.arange(m) + 0.5) / m
    best = None
    for l in np.geomspace(*L_RANGE, 240):
        basis = atom_values(x, c, np.full(m, l))
        ridged = np.r_[basis, np.sqrt(RIDGE * len(x)) * np.eye(m)]
        solution = lsq_linear(
            ridged, np.r_[target, np.zeros(m)], bounds=(-AMPLITUDE_SDS, AMPLITUDE_SDS)
        )
        s = solution.x
        error = np.linalg.norm(basis @ s - target) / np.linalg.norm(target)
        if best is None or solution.cost < best["cost"]:
            best = dict(
                c=c, l=np.full(m, l), s=s, cost=solution.cost, error=float(error)
            )
    return best


def fit_free_atoms(
    x, target, start: dict, n_restarts: int = 8, seed: int = 0, ridge: float = RIDGE
):
    """Ridge least squares over lengthscales, centres and amplitudes inside the parameter box."""
    m = len(start["c"])
    rng = np.random.default_rng(seed)
    lo = np.r_[np.full(m, np.log(L_RANGE[0])), np.full(m, -1.0), np.full(m, -4.0)]
    hi = np.r_[np.full(m, np.log(L_RANGE[1])), np.full(m, 1.0), np.full(m, 4.0)]

    def unpack(z):
        return np.exp(z[:m]), z[m : 2 * m], z[2 * m :]

    def residual(z):
        l, c, s = unpack(z)
        return np.r_[atom_values(x, c, l) @ s - target, np.sqrt(ridge * len(x)) * s]

    best = None
    for restart in range(n_restarts):
        # the gridded fit, then perturbed copies and uniform draws of the box
        if restart == 0:
            z0 = np.r_[np.log(start["l"]), start["c"], start["s"]]
        elif restart % 2:
            z0 = np.r_[np.log(start["l"]), start["c"], start["s"]]
            z0 = z0 + rng.normal(size=3 * m) * np.r_[np.ones(m), 0.1 * np.ones(2 * m)]
        else:
            z0 = lo + (hi - lo) * rng.random(3 * m)
        z0 = np.clip(z0, lo + 1e-9, hi - 1e-9)
        solution = least_squares(residual, z0, bounds=(lo, hi), max_nfev=300)
        l, c, s = unpack(solution.x)
        error = np.linalg.norm(atom_values(x, c, l) @ s - target)
        if best is None or solution.cost < best["cost"]:
            best = dict(
                c=c,
                l=l,
                s=s,
                cost=solution.cost,
                error=float(error / np.linalg.norm(target)),
            )
    return best


def figure():
    x = np.linspace(-1, 1, 801)
    target = two_scale_target(x)
    fixed = fit_fixed_grid(x, target)
    free = fit_free_atoms(x, target, fixed)
    numbers = dict(
        fixed_error=fixed["error"],
        fixed_l=float(fixed["l"][0]),
        free_error=free["error"],
        free_l=sorted(free["l"].tolist()),
        free_max_sds=float(np.abs(free["s"]).max()),
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(6.5, 2.5), sharex=True, sharey=True, layout="constrained"
    )
    panels = (
        (fixed, ORANGE, LIGHT_ORANGE, "Fixed grid, one shared lengthscale"),
        (free, BLUE, LIGHT_BLUE, "Free centers and lengthscales"),
    )
    for ax, (fit, color, tint, title) in zip(axes, panels):
        atoms = atom_values(x, fit["c"], fit["l"]) * fit["s"]
        ax.plot(x, atoms[:, 0], color=tint, lw=0.7, label="weighted atoms")
        ax.plot(x, atoms[:, 1:], color=tint, lw=0.7)
        ax.plot(
            x, target, color=REFERENCE, lw=3.0, solid_capstyle="round", label="target"
        )
        ax.plot(x, atoms.sum(-1), color=color, lw=1.4, label="best fit, 16 atoms")
        ax.legend(loc="lower right", handlelength=1.4)
        ax.set_title(title, loc="left")
        ax.set_xlabel("$x$")
        ax.text(
            0.03,
            0.95,
            f"relative $L^2$ error {fit['error']:.3f}",
            transform=ax.transAxes,
            va="top",
        )
    axes[0].set_ylabel("$u(x)$")

    return fig, numbers


if __name__ == "__main__":
    draw("class", figure)
