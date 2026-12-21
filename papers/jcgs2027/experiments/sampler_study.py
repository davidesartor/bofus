"""Sampler study on [-1, 1]^d: covariance, wall variance, kurtosis and reach figures.

NumPy only; the Monte Carlo panel uses a transcription of alga.sampling.sample_functions.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from einops import reduce
from jaxtyping import Float
from scipy.special import erf
from scipy.stats import qmc

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = 2.0
IMAGES = np.arange(-4, 5) * W
LAMBDA_MAX = 0.25 * W**2
M = 16
KAPPAS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUES = {1: "#8fbdf0", 3: "#257de0", 8: "#0d3d7a"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PAPER = Path(__file__).resolve().parents[1]
EXPLORATORY = PAPER.parents[1] / "reports/rkhs-sampling/results.json"


def lambda_floor(m: int, d: int, coverage: float = 1.0) -> float:
    """Smallest target squared lengthscale that m matched atoms cover (m v = coverage)."""
    return W**2 / np.pi * (coverage / m) ** (2 / d)


def log_uniform_nodes(lo: float, hi: float, n: int = 256) -> Float[np.ndarray, "L"]:
    """Midpoint quadrature nodes of the log-uniform law on [lo, max(hi, lo)]."""
    return lo * (max(hi, lo) / lo) ** ((np.arange(n) + 0.5) / n)


def wrapped_atom(r, l) -> Float[np.ndarray, "..."]:
    """Atom exp(-r^2 / 2l) summed over its periodic images; r and l broadcast."""
    r, l = np.broadcast_arrays(np.asarray(r, float), np.asarray(l, float))
    return np.exp(-((r[..., None] + IMAGES) ** 2) / (2 * l[..., None])).sum(-1)


def circle_energy(l) -> Float[np.ndarray, "..."]:
    """Circle mean of a wrapped atom squared, per dimension."""
    l = np.asarray(l, float)
    return np.sqrt(np.pi * l) / W * wrapped_atom(0.0, 2 * l)


def wrapped_correlation(
    r: Float[np.ndarray, "R"], lam: Float[np.ndarray, "L"]
) -> Float[np.ndarray, "R L"]:
    """Correlation of the periodic RBF kernel of squared lengthscale lam."""
    return wrapped_atom(r[:, None], lam) / wrapped_atom(0.0, lam)


def sample_mixtures(rng, n: int, m: int, d: int):
    """Centres and squared lengthscales (n, m, d) and amplitudes (n, m) of the prior on circles."""
    floor = lambda_floor(m, d)
    u = qmc.Sobol(d, scramble=True, seed=rng).random(n)
    lam = floor * (max(LAMBDA_MAX, floor) / floor) ** u
    l = np.repeat(lam[:, None, :] / 2, m, axis=1)

    # one centre per stratum of width W / m in every dimension
    strata = np.argsort(rng.random((n, m, d)), axis=1)
    c = -1 + W * (strata + rng.random((n, m, d))) / m

    a = rng.standard_normal((n, m)) / np.sqrt(m * circle_energy(l).prod(-1))
    return c, l, a


def covariance_study(rng, n_draws: int, m: int) -> dict:
    """Sampler against its target on a circle, and the tilt of width-independent amplitudes."""
    out = {}
    r = np.linspace(0, W / 2, 101)

    # d = 1: lag covariance of Monte Carlo draws on a grid of the circle
    target = wrapped_correlation(r, log_uniform_nodes(lambda_floor(m, 1), LAMBDA_MAX))
    G = 64
    x = -1 + W * np.arange(G) / G
    c, l, a = sample_mixtures(rng, n_draws, m, 1)
    u = []
    for i in range(0, n_draws, 512):
        gap = (x - c[i : i + 512, :, 0, None] + W / 2) % W - W / 2
        u.append(
            np.einsum(
                "nm,nmg->ng",
                a[i : i + 512],
                wrapped_atom(gap, l[i : i + 512, :, 0, None]),
            )
        )
    u = np.concatenate(u)
    cov = np.array([np.mean(u * np.roll(u, -s, axis=1)) for s in range(G // 2 + 1)])
    mc_r = W * np.arange(G // 2 + 1) / G
    mc_target = wrapped_correlation(
        mc_r, log_uniform_nodes(lambda_floor(m, 1), LAMBDA_MAX)
    )
    out["circle"] = dict(
        r=r.tolist(),
        target=target.mean(-1).tolist(),
        mc_r=mc_r.tolist(),
        mc_correlation=(cov / cov[0]).tolist(),
        mc_variance=float(cov[0]),
        mc_max_error=float(np.abs(cov / cov[0] - mc_target.mean(-1)).max()),
        n_draws=n_draws,
    )

    # diagonal x - x' = (r, ..., r): one amplitude law for all widths tilts lambda by e(lambda / 2)
    for d in BLUES:
        lam = log_uniform_nodes(lambda_floor(m, d), LAMBDA_MAX)
        rho = wrapped_correlation(r, lam)
        tilt = circle_energy(lam / 2)
        out[f"diagonal_d{d}"] = dict(
            target=(rho.mean(-1) ** d).tolist(),
            tilted=(((rho * tilt).sum(-1) / tilt.sum()) ** d).tolist(),
        )
    return out


def wall_study(m: int) -> dict:
    """Variance of u(x) on the interval, d = 1, for three ways to place and scale the atoms."""
    x = np.linspace(-1, 1, 201)
    l = log_uniform_nodes(lambda_floor(m, 1), LAMBDA_MAX)[:, None] / 2
    s = np.sqrt(l)
    inside = 0.5 * (erf((1 - x) / s) - erf((-1 - x) / s))
    padded = 0.5 * (erf((1 + 2 * s - x) / s) - erf((-1 - 2 * s - x) / s))
    box_energy = (
        np.sqrt(np.pi * l) * W * erf(W / s) + l * np.expm1(-(W**2) / l)
    ) / W**2
    profiles = dict(
        circle_energy=inside.mean(0),
        padded_centres=padded.mean(0),
        box_energy=(np.sqrt(np.pi * l) / W * inside / box_energy).mean(0),
    )
    return dict(
        x=x.tolist(),
        **{k: v.tolist() for k, v in profiles.items()},
        at_wall={k: float(v[0]) for k, v in profiles.items()},
        at_centre={k: float(v[100]) for k, v in profiles.items()},
        box_mean={k: float(np.trapezoid(v, x) / W) for k, v in profiles.items()},
    )


def moment_ratios(lam: Float[np.ndarray, "L"], m: int, x: float = 0.0, n: int = 256):
    """Per-dimension factors of E[S^2] / (E S)^2, S = sum_i psi_i(x)^2: one atom, two LHS atoms."""
    grid = -1 + W * (np.arange(m * n) + 0.5) / (m * n)
    gap = (x - grid + W / 2) % W - W / 2
    psi2 = wrapped_atom(gap, lam[:, None] / 2) ** 2
    stratum = reduce(psi2, "L (m n) -> L m", "mean", m=m)
    mean = stratum.mean(-1)
    same = (psi2**2).mean(-1) / mean**2
    distinct = (stratum.sum(-1) ** 2 - (stratum**2).sum(-1)) / (m * (m - 1)) / mean**2
    return same, distinct


def excess_kurtosis(same, distinct, m: int, d: int, lhs: bool):
    """Exact excess kurtosis of u(x) from per-dimension factors averaged over the lengthscale law."""
    pairs = distinct**d if lhs else 1.0
    return 3 * (same**d / m + (m - 1) / m * pairs - 1)


def kurtosis_study(m: int) -> dict:
    """Excess kurtosis against coverage for one lambda in every dimension, and under the prior."""
    out = {}
    coverage = np.geomspace(0.1, 12, 200)
    for d in (1, 2):
        same, distinct = moment_ratios(lambda_floor(m, d, coverage), m)
        v = coverage / m
        at_floor = moment_ratios(np.array([lambda_floor(m, d)]), m)
        out[f"d{d}"] = dict(
            coverage=coverage.tolist(),
            independent=excess_kurtosis(same, distinct, m, d, lhs=False).tolist(),
            latin=excess_kurtosis(same, distinct, m, d, lhs=True).tolist(),
            narrow=(3 / m * (1 / v - 1)).tolist(),
            floor_independent=float(excess_kurtosis(*at_floor, m, d, lhs=False)[0]),
            floor_latin=float(excess_kurtosis(*at_floor, m, d, lhs=True)[0]),
        )

    # u(x) has unit variance given lambda, so its kurtosis under the prior is the mean over lambda
    out["prior"] = {}
    for d in (1, 2, 3, 8, 27):
        nodes = log_uniform_nodes(lambda_floor(m, d), LAMBDA_MAX)
        entry = {}
        for name, x in (("boundary", 0.0), ("middle", W / (2 * m))):
            same_d, distinct_d = (f.mean() for f in moment_ratios(nodes, m, x))
            entry[f"independent_{name}"] = float(
                excess_kurtosis(same_d, distinct_d, m, d, False)
            )
            entry[f"latin_{name}"] = float(
                excess_kurtosis(same_d, distinct_d, m, d, True)
            )
        out["prior"][f"d{d}"] = entry
    return out


def check_kurtosis(rows: list[dict]):
    """Print the exact kurtosis beside the Monte Carlo estimates of the exploratory study."""
    print("kurtosis check: d m lambda centres | Monte Carlo | exact")
    for row in rows:
        same, distinct = moment_ratios(np.array([row["lam"]]), row["m"])
        lhs = row["centres"] == "lhs"
        exact = excess_kurtosis(same, distinct, row["m"], row["d"], lhs)[0]
        if row["m"] in (8, 16) and row["lam"] > 5e-3:
            print(
                f"  {row['d']} {row['m']:2d} {row['lam']:.4f} {row['centres']:3s} | "
                f"{row['excess_kurtosis']:7.3f} | {exact:7.3f}"
            )


def reach_summary(rows: list[dict]) -> list[dict]:
    """Quartiles over targets of the exploratory reach study (m = 8) per d, sampler and kappa."""
    out = []
    for d, kind, kappa in sorted({(r["d"], r["kind"], r["kappa"]) for r in rows}):
        sel = [r for r in rows if (r["d"], r["kind"], r["kappa"]) == (d, kind, kappa)]
        entry = dict(d=d, kind=kind, kappa=kappa, n=len(sel))
        for key in ("coverage_gap", "final"):
            entry[key] = np.percentile([r[key] for r in sel], [25, 50, 75]).tolist()
        out.append(entry)
    return out


def style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "axes.unicode_minus": False,
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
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
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "lines.linewidth": 1.5,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def covariance_figure(out: Path, covariance: dict, walls: dict, m: int):
    fig, (left, middle, right) = plt.subplots(
        1, 3, figsize=(6.5, 2.15), layout="constrained"
    )
    r = np.array(covariance["circle"]["r"])

    circle = covariance["circle"]
    left.plot(
        r,
        circle["target"],
        color=INK,
        lw=1.0,
        label=r"target $\mathrm{E}_\pi[k_\lambda]$",
    )
    left.plot(
        circle["mc_r"][::2],
        circle["mc_correlation"][::2],
        "o",
        color=BLUE,
        ms=3.5,
        mec="white",
        mew=0.5,
        label=f"sampler, {circle['n_draws']} draws",
    )
    left.set(
        title="Circle, $d=1$",
        xlabel="lag $|x-x'|$",
        ylabel="correlation",
        ylim=(0, 1.02),
    )
    left.legend(loc="upper right", handlelength=1.4)

    for d, color in BLUES.items():
        curves = covariance[f"diagonal_d{d}"]
        middle.plot(r, curves["target"], color=color)
        middle.plot(r, curves["tilted"], color=color, ls=(0, (3, 1.5)), lw=1.2)
        middle.annotate(
            f"$d={d}$",
            (r[-1], curves["target"][-1]),
            (4, {1: -5, 3: 4, 8: -1}[d]),
            textcoords="offset points",
            va="center",
        )
    middle.plot([], [], color=MUTED, label=r"scaled by $e(\ell)$")
    middle.plot(
        [],
        [],
        color=MUTED,
        ls=(0, (3, 1.5)),
        lw=1.2,
        label="not scaled",
    )
    middle.set(title="Diagonal of a torus", xlabel="lag per coordinate", ylim=(0, 1.02))
    middle.legend(loc="upper right", handlelength=1.8)

    x = np.array(walls["x"])
    right.axhline(1, color=MUTED, lw=0.5)
    profiles = (
        ("box_energy", BLUE, 1.8, "-", "in-box energy (used)"),
        ("circle_energy", ORANGE, 1.2, (0, (3, 1.5)), "energy of a circle"),
        ("padded_centres", AQUA, 1.2, (0, (1, 1)), "centers past the walls"),
    )
    for key, color, width, dashes, label in profiles:
        right.plot(x, walls[key], color=color, lw=width, ls=dashes, label=label)
    right.legend(loc="lower center", handlelength=1.8)
    right.set(
        title="Interval, $d=1$",
        xlabel="$x$",
        ylabel=r"$\mathrm{Var}\,u(x)$",
        ylim=(0.45, 1.22),
    )

    for ax in (left, middle, right):
        ax.title.set_ha("left")
        ax.title.set_position((0, 1))
    fig.savefig(out / "sampler_covariance.pdf")
    fig.savefig(out / "sampler_covariance.png", dpi=200)
    plt.close(fig)


def gaussianity_figure(out: Path, kurtosis: dict, m: int):
    fig, axes = plt.subplots(
        1, 2, figsize=(5.4, 2.3), sharex=True, sharey=True, layout="constrained"
    )
    for ax, d in zip(axes, (1, 2)):
        curves = kurtosis[f"d{d}"]
        coverage = np.array(curves["coverage"])
        narrow = np.array(curves["narrow"])
        ax.axvline(1, color=MUTED, lw=0.5)
        ax.plot(
            coverage, curves["independent"], color=BLUE, label="independent centers"
        )
        ax.plot(
            coverage, curves["latin"], color=ORANGE, label="Latin hypercube centers"
        )
        ax.plot(
            coverage,
            narrow,
            color=INK,
            lw=0.7,
            ls=(0, (3, 2)),
            label="narrow atoms, $(3/m)(1/v-1)$",
        )
        ax.set(xscale="log", yscale="log", xlabel="coverage $mv$", ylim=(1e-3, 1e2))
        ax.set_title(f"$d={d}$", loc="left")
    axes[0].set_ylabel("excess kurtosis of $u(x)$")
    axes[0].annotate(
        "coverage floor",
        (1, 1.5e-3),
        (3, 0),
        textcoords="offset points",
        fontsize=7,
        color=MUTED,
    )
    axes[1].legend(loc="lower left", handlelength=1.8)
    fig.savefig(out / "sampler_gaussianity.pdf")
    fig.savefig(out / "sampler_gaussianity.png", dpi=200)
    plt.close(fig)


def reach_figure(out: Path, summary: list[dict]):
    fig, axes = plt.subplots(
        2, 2, figsize=(5.4, 3.6), sharex=True, sharey="row", layout="constrained"
    )
    rows = (
        ("coverage_gap", "coverage gap"),
        ("final", "relative $L^2$ error"),
    )
    samplers = (
        ("iid", BLUE, r"independent centers, $\lambda$ per atom"),
        ("stratified", ORANGE, r"the sampler: Latin hypercube, $\lambda$ per draw"),
    )
    for i, (key, ylabel) in enumerate(rows):
        for j, d in enumerate((1, 2)):
            ax = axes[i, j]
            for (kind, color, label), dodge in zip(samplers, (0.96, 1.04)):
                sel = [e for e in summary if (e["d"], e["kind"]) == (d, kind)]
                kappa = np.array([e["kappa"] for e in sel]) * dodge
                low, median, high = np.array([e[key] for e in sel]).T
                ax.vlines(kappa, low, high, color=color, lw=0.8)
                ax.plot(
                    kappa,
                    median,
                    "o-",
                    color=color,
                    ms=3.5,
                    mec="white",
                    mew=0.5,
                    label=label,
                )
            (uniform,) = [e for e in summary if (e["d"], e["kind"]) == (d, "uniform")]
            ax.axhline(
                uniform[key][1],
                color=MUTED,
                lw=0.8,
                ls=(0, (3, 1.5)),
                label="uniform parameters",
            )
            ax.set_xscale("log", base=2)
            ax.set_xticks(KAPPAS, ["1/4", "1/2", "1", "2", "4", "8"])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(f"$d={d}$", loc="left")
            else:
                ax.set(yscale="log", xlabel=r"widening $\kappa$ of the atoms")
        axes[i, 0].set_ylabel(ylabel)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=1,
        handlelength=1.8,
    )
    fig.savefig(out / "sampler_reach.pdf")
    fig.savefig(out / "sampler_reach.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=PAPER / "latex/figures")
    parser.add_argument("--draws", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    exploratory = json.loads(EXPLORATORY.read_text())

    check_kurtosis(exploratory["kurtosis"])
    results = dict(
        m=M,
        covariance=covariance_study(rng, args.draws, M),
        walls=wall_study(M),
        kurtosis=kurtosis_study(M),
        reach=reach_summary(exploratory["reach"]),
    )
    (args.out / "sampler_study.json").write_text(json.dumps(results))

    style()
    covariance_figure(args.out, results["covariance"], results["walls"], M)
    gaussianity_figure(args.out, results["kurtosis"], M)
    reach_figure(args.out, results["reach"])

    circle, walls = results["covariance"]["circle"], results["walls"]
    print(
        "circle: variance",
        circle["mc_variance"],
        "max correlation error",
        circle["mc_max_error"],
    )
    for d in BLUES:
        curves = results["covariance"][f"diagonal_d{d}"]
        print(
            f"diagonal d={d} at lag 1: target {curves['target'][-1]:.3f} tilted {curves['tilted'][-1]:.3f}"
        )
    for key in ("at_wall", "at_centre", "box_mean"):
        print(key, {k: round(v, 4) for k, v in walls[key].items()})
    for d in (1, 2):
        curves = results["kurtosis"][f"d{d}"]
        print(
            f"kurtosis at the floor d={d}: independent {curves['floor_independent']:.3f} latin {curves['floor_latin']:.3f}"
        )
    for d, entry in results["kurtosis"]["prior"].items():
        print("kurtosis under the prior", d, {k: round(v, 3) for k, v in entry.items()})
    for entry in results["reach"]:
        if entry["kappa"] == 1.0:
            print(
                "reach",
                entry["d"],
                entry["kind"],
                f"gap {entry['coverage_gap'][1]:.3f} final {entry['final'][1]:.2e}",
            )


if __name__ == "__main__":
    main()
