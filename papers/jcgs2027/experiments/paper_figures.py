"""Figures of the paper that need no BO sweep, drawn from experiments/data (experiments.studies).

    uv run python -m experiments.paper_figures [class draws geometry ...]

NumPy and matplotlib only. Writes latex/figures/<name>.{pdf,png} and the quoted numbers in
latex/figures/studies.json.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from jaxtyping import Float
from scipy.optimize import least_squares, lsq_linear
from scipy.special import erf

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from experiments import sampler_study as closed

PAPER = Path(__file__).resolve().parents[1]
FIGURES = PAPER / "latex/figures"
DATA = PAPER / "experiments/data"

W = 2.0
M = 16
L_RANGE = (1e-3, 1.0)
AMPLITUDE_SDS = 4.0
RIDGE = 1e-4

BLUE, ORANGE = "#257de0", "#f47230"
LIGHT_BLUE, LIGHT_ORANGE = "#a8cbf3", "#fac7a8"
NAVY = "#0d3d7a"
INK, MUTED, GRID, REFERENCE = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
SIGNED = LinearSegmentedColormap.from_list(
    "purple_gray_green", ["#3d1a66", "#a05ee0", "#eeeeee", "#00b894", "#00493b"]
)


def style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.5,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def save(fig, name: str):
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


def box_energy(l: Float[np.ndarray, "..."]) -> Float[np.ndarray, "..."]:
    """Mean over the interval of a unit atom squared, its centre uniform on the interval."""
    return (
        np.sqrt(np.pi * l) * W * erf(W / np.sqrt(l)) + l * np.expm1(-(W**2) / l)
    ) / W**2


def atom_values(
    x: Float[np.ndarray, "G"], c: Float[np.ndarray, "m"], l: Float[np.ndarray, "m"]
) -> Float[np.ndarray, "G m"]:
    """Atoms exp(-(x - c)^2 / 2l) scaled to one prior standard deviation of amplitude."""
    scale = 1 / np.sqrt(len(c) * box_energy(l))
    return scale * np.exp(-((x[:, None] - c) ** 2) / (2 * l))


def two_scale_target(x: Float[np.ndarray, "G"]) -> Float[np.ndarray, "G"]:
    """A slow wave with one narrow Lorentzian peak: outside every finite RBF mixture."""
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


def class_figure(numbers: dict):
    """One target, sixteen atoms: gridded with a shared lengthscale against free atoms."""
    x = np.linspace(-1, 1, 801)
    target = two_scale_target(x)
    fixed = fit_fixed_grid(x, target)
    free = fit_free_atoms(x, target, fixed)
    numbers["class"] = dict(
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

    save(fig, "class")


def draws_figure(numbers: dict):
    """Candidates as functions: GP paths, the sampler at the same lambdas, uniform parameters."""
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
    numbers["draws"] = dict(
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
    save(fig, "draws")


def geometry_figure(numbers: dict):
    """What the parameter distance misses: saturation in a centre shift, and relabelled atoms."""
    data = np.load(DATA / "draws.npz")
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.5), layout="constrained")

    shift = data["shift"]
    curves = (
        ("narrow", BLUE, "-", "narrow atom"),
        ("wide", NAVY, "-", "wide atom"),
        ("weak", BLUE, (0, (3, 1.5)), "narrow atom, a quarter of the amplitude"),
    )
    for key, color, dashes, label in curves:
        left.plot(shift, data[f"shift_{key}"], color=color, ls=dashes)
    left.annotate(
        "narrow atom",
        (0.4, data["shift_narrow"][40]),
        (0, 5),
        textcoords="offset points",
    )
    left.annotate(
        "wide atom", (0.3, data["shift_wide"][30]), (6, -9), textcoords="offset points"
    )
    left.annotate(
        "narrow, amplitude / 4",
        (0.4, data["shift_weak"][40]),
        (0, 5),
        textcoords="offset points",
    )
    left.set(
        xlabel="shift of the center",
        ylabel="relative $L^2$ distance moved",
        xlim=(0, 1),
        ylim=(0, 0.42),
    )
    left.set_title("Moving the center of one atom, $d=1$", loc="left")

    rng = np.random.default_rng(0)
    shown = rng.choice(len(data["pairs_l2"]), 2500, replace=False)
    right.plot(
        data["pairs_parameter"][shown],
        data["pairs_l2"][shown],
        ".",
        color=REFERENCE,
        ms=2.5,
        alpha=0.6,
        mew=0,
        rasterized=True,
    )
    right.plot(
        data["relabelled_parameter"],
        data["relabelled_l2"],
        "o",
        color=BLUE,
        ms=3.5,
        mec="white",
        mew=0.5,
        clip_on=False,
        zorder=3,
    )
    right.annotate("pairs of independent draws", (0.2, 3.25), color=INK)
    right.annotate(
        "the same function,\natoms listed in another order",
        (0.265, 0.0),
        (0, 9),
        textcoords="offset points",
        ha="center",
        bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5),
    )
    right.set(
        xlabel="parameter distance (unit cube, per coordinate)",
        ylabel="relative $L^2$ distance",
        ylim=(-0.08, 3.7),
    )
    right.set_title("Pairs of candidates, $d=2$", loc="left")
    numbers["geometry"] = dict(
        saturation={k: float(data[f"shift_{k}"].max()) for k, *_ in curves},
        pairs_parameter=np.percentile(data["pairs_parameter"], [0, 50, 100]).tolist(),
        pairs_l2=np.percentile(data["pairs_l2"], [0, 50, 100]).tolist(),
        relabelled_parameter=np.percentile(
            data["relabelled_parameter"], [0, 50, 100]
        ).tolist(),
        relabelled_l2_max=float(data["relabelled_l2"].max()),
        correlation=float(np.corrcoef(data["pairs_parameter"], data["pairs_l2"])[0, 1]),
    )
    save(fig, "geometry")


def samplercheck_figure(numbers: dict):
    """Package draws against the closed forms: circle covariance, amplitude tilt, wall variance."""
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
    numbers["samplercheck"] = dict(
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
    save(fig, "samplercheck")


def gaussianity_figure(numbers: dict):
    """Excess kurtosis against coverage, draws at three coverages, and kurtosis under the prior."""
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
    numbers["gaussianity"] = dict(
        dims=dims,
        exact_independent=np.round(exact[False], 3).tolist(),
        exact_latin=np.round(exact[True], 3).tolist(),
        monte_carlo=checks["kurtosis"],
    )
    save(fig, "gaussianity")


def reach_figure(numbers: dict):
    """Error to GP targets of the best raw draw and after descent from the best three, per law."""
    rows = json.loads((DATA / "reach.json").read_text())
    dims = sorted({r["d"] for r in rows})
    settings = sorted({(r["kind"] != "uniform", r["kappa"]) for r in rows})
    fig, axes = plt.subplots(
        1, len(dims), figsize=(6.5, 2.4), sharey=True, layout="constrained"
    )
    summary = []
    for ax, d in zip(np.atleast_1d(axes), dims):
        for j, (is_sampler, kappa) in enumerate(settings):
            kind = "sampler" if is_sampler else "uniform"
            chosen = [
                r for r in rows if (r["d"], r["kind"], r["kappa"]) == (d, kind, kappa)
            ]
            if not chosen:
                continue
            color, tint = (BLUE, LIGHT_BLUE) if is_sampler else (ORANGE, LIGHT_ORANGE)
            entry = dict(d=d, kind=kind, kappa=kappa, n=len(chosen))
            for key, offset, face in (("raw", -0.16, tint), ("final", 0.16, color)):
                q25, q50, q75 = np.percentile([r[key] for r in chosen], [25, 50, 75])
                ax.vlines(j + offset, q25, q75, color=face, lw=1.6, capstyle="round")
                ax.plot(j + offset, q50, "o", color=face, ms=4.5, mec="white", mew=0.6)
                entry[key] = [float(q25), float(q50), float(q75)]
            summary.append(entry)
        labels = ["uniform"] + [f"{k:g}" for s, k in settings if s]
        ax.set_xticks(range(len(settings)), labels)
        ax.set_xlabel(r"prior, lengthscale factor $\kappa$", x=0.62)
        ax.set(yscale="log", xlim=(-0.6, len(settings) - 0.4))
        ax.grid(axis="x", visible=False)
        ax.set_title(f"$d={d}$", loc="left")
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("relative $L^2$ error to the target")
    last = np.atleast_1d(axes)[-1]
    last.plot([], [], "o", color=LIGHT_BLUE, ms=4.5, label="best of 64 raw draws")
    last.plot([], [], "o", color=BLUE, ms=4.5, label="after descent from the best 3")
    last.legend(loc="lower right", handletextpad=0.2)
    numbers["reach"] = summary
    save(fig, "reach")


def l2limit_figure(numbers: dict):
    """Ambient RKHS against L2 as l0 -> 0: distances (line and box) and the surrogate posterior."""
    results = json.loads((DATA / "l2_limit/l2_limit.json").read_text())
    l0 = np.array(results["l0"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.4), layout="constrained")
    dashes = (0, (3, 1.5))
    for d, color in (("1", LIGHT_BLUE), ("2", BLUE), ("3", NAVY)):
        errors = results["distance"][d]
        left.plot(l0, errors["line"], color=color)
        left.plot(l0, errors["box"], color=color, ls=dashes, lw=1.2)
        left.annotate(
            f"$d={d}$",
            (l0[-1], errors["box"][-1]),
            (-4, 0),
            textcoords="offset points",
            va="center",
            annotation_clip=False,
        )
    left.plot([], [], color=MUTED, label=r"against $L^2(\mathbb{R}^d)$")
    left.plot([], [], color=MUTED, ls=dashes, lw=1.2, label="against $L^2$ on the box")
    left.legend(loc="upper left", handlelength=1.8)
    left.set(
        xscale="log",
        yscale="log",
        xlabel=r"ambient squared lengthscale $\ell_0$",
        ylabel="relative error of the squared distance",
    )
    left.invert_xaxis()
    left.set_title("Distances", loc="left")

    right.plot(l0, results["posterior"]["mean"], color=BLUE)
    right.plot(l0, results["posterior"]["std"], color=NAVY, ls=dashes, lw=1.2)
    right.annotate(
        "posterior mean",
        (l0[5], results["posterior"]["mean"][5]),
        (6, 4),
        textcoords="offset points",
    )
    right.annotate(
        "posterior standard deviation",
        (l0[5], results["posterior"]["std"][5]),
        (6, -10),
        textcoords="offset points",
    )
    right.set(
        xscale="log",
        yscale="log",
        xlabel=r"ambient squared lengthscale $\ell_0$",
        ylabel="largest gap to the $L^2$ surrogate",
    )
    right.invert_xaxis()
    right.set_title("Surrogate posterior, $d=2$", loc="left")
    numbers["l2limit"] = dict(
        l0=l0.tolist(),
        distance=results["distance"],
        posterior=results["posterior"],
    )
    save(fig, "l2limit")


FIGURE_FUNCTIONS = {
    "class": class_figure,
    "draws": draws_figure,
    "geometry": geometry_figure,
    "samplercheck": samplercheck_figure,
    "gaussianity": gaussianity_figure,
    "reach": reach_figure,
    "l2limit": l2limit_figure,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("figures", nargs="*", default=list(FIGURE_FUNCTIONS))
    args = parser.parse_args()
    style()
    path = FIGURES / "studies.json"
    numbers = json.loads(path.read_text()) if path.exists() else {}
    for name in args.figures:
        FIGURE_FUNCTIONS[name](numbers)
        print(name, json.dumps(numbers.get(name), indent=1))
    path.write_text(json.dumps(numbers, indent=1))


if __name__ == "__main__":
    main()
