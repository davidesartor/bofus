"""Build the poster's result panels directly from ys_filtered.parquet.

usage: python make_result_figs.py <ys_filtered.parquet> <outdir> <solutions.json>
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import blended_transform_factory
from scipy.optimize import brentq

data_path, out, solutions_path = sys.argv[1:]
os.makedirs(out, exist_ok=True)
data = pd.read_parquet(data_path)
solutions = json.load(open(solutions_path))

# match the poster's Nimbus Sans
FONT_DIR = "/usr/share/fonts/opentype/urw-base35/"
for face in ("NimbusSans-Regular.otf", "NimbusSans-Bold.otf"):
    if os.path.exists(FONT_DIR + face):
        font_manager.fontManager.addfont(FONT_DIR + face)
plt.rcParams.update(
    {
        "font.family": ["Nimbus Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Nimbus Sans",
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
    }
)

INK, GRAY, RULE, GRID = "#212721", "#63666A", "#B9BDBF", "#ECEDEE"
MAROON, YELLOW = "#840028", "#FFC72C"
TITLE = dict(fontsize=15, color=INK, pad=5, loc="left", fontweight="bold")

STY = {
    "ours": ("L0MO (ours)", MAROON, 3.2, 10),
    "kundu": ("Kundu", "#D99A00", 1.7, 5),
    "vien": ("Vien", "#4F8A9B", 1.7, 5),
    "shilton": ("Shilton", "#8E959A", 1.7, 5),
    "vellanky": ("Vellanki", "#8C7BC0", 1.7, 5),
}
# the paper's L0MO is the Euclidean-gradient run
RUN_OF = {"ours": "ours_no_natural_grad"}
TARGETS = {
    "GramacyLee": "gramacylee",
    "Ackley": "ackley",
    "Hartmann": "hartmann",
    "Rosenbrock": "rosenbrock",
    "Michalewicz": "michalewicz",
    "Brachistochrone": "brachistochrone",
    "MNIST": "mnist",
    "Pendulum": "pendulum",
    "Pinwheel": "pinwheel",
    "Hopper": "hopper",
}
BUDGET = 110
# y-limits ignore the initial design so the spike of the first draws doesn't flatten the curves
SKIP_INITIAL = 6


def cycloid_time() -> float:
    """Descent time along the optimal cycloid between the brachistochrone endpoints."""
    theta = brentq(
        lambda t: (t - np.sin(t)) / (1 - np.cos(t)) - 3.0, 1e-6, 2 * np.pi - 1e-6
    )
    radius = 1.0 / (1 - np.cos(theta))
    return np.sqrt(radius / 9.81) * theta


def median_and_ci(values):
    n = values.shape[0]
    q = 1.96 * np.sqrt(0.25 / n)
    return (
        np.median(values, axis=0),
        np.quantile(values, 0.5 - q, axis=0),
        np.quantile(values, 0.5 + q, axis=0),
    )


def runs_by_acquisition(group):
    # rows keep run order within each acquisition, so a stable sort on i recovers (run, iteration)
    i = group["i"].to_numpy()
    y = group["y"].to_numpy()
    return y[np.argsort(i, kind="stable")].reshape(group["i"].nunique(), -1).T


def style_axes(ax):
    ax.set_box_aspect(1)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(RULE)
        ax.spines[spine].set_linewidth(1.0)
    ax.tick_params(labelsize=14, length=0, pad=3, colors=GRAY)
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.set_axisbelow(True)


def curves(ax, title, scale=1.0, offset=0.0):
    """Median best-so-far with a 95% CI band for every method that ran on this target."""
    panel = data[data["target_fn"] == TARGETS[title]]
    x = np.arange(1, BUDGET + 1)
    shown = []
    for method in ["vellanky", "shilton", "vien", "kundu", "ours"]:
        group = panel[panel["method"] == RUN_OF.get(method, method)]
        if group.empty:
            continue
        best = scale * (
            np.minimum.accumulate(runs_by_acquisition(group), axis=-1) + offset
        )
        median, lower, upper = median_and_ci(best)
        _, color, width, zorder = STY[method]
        ax.fill_between(
            x,
            lower,
            upper,
            color=color,
            alpha=0.18 if method == "ours" else 0.05,
            lw=0,
            zorder=zorder - 1,
        )
        ax.plot(
            x,
            median,
            color=color,
            lw=width,
            zorder=zorder,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
        if method == "ours":
            ax.plot(
                x[-1],
                median[-1],
                "o",
                ms=6.5,
                color=color,
                zorder=zorder + 1,
                clip_on=False,
            )
        shown.append((median, lower))

    lo = min(lower[SKIP_INITIAL:].min() for _, lower in shown)
    hi = max(median[SKIP_INITIAL:].max() for median, _ in shown)
    pad = 0.06 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(1, BUDGET)
    ax.set_xticks([50, 100])
    ax.yaxis.set_major_locator(MaxNLocator(2))
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v/1000:g}k" if abs(v) >= 1000 else f"{v:g}")
    )
    style_axes(ax)
    # y labels sit inside the panel, above their grid line, so panels keep their width
    ax.tick_params(axis="y", pad=-3, labelsize=12.5)
    ax.yaxis.set_zorder(20)
    for tick in ax.yaxis.get_major_ticks():
        tick.label1.set(ha="left", va="bottom", bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.6))
    ax.set_title(title, **TITLE)


def axis_hints(axs):
    """Label the shared x axis once."""
    axs[len(axs) // 2].set_xlabel("evaluations", fontsize=12.5, color=GRAY, labelpad=3)


def legend(fig, axs, titles):
    present = [
        m
        for m in STY
        if any(
            not data[(data.target_fn == TARGETS[t]) & (data.method == RUN_OF.get(m, m))].empty
            for t in titles
        )
    ]
    handles = [
        Line2D([], [], color=STY[m][1], lw=STY[m][2] + 1.0, solid_capstyle="round")
        for m in present
    ]
    fig.canvas.draw()
    middle = 0.5 * (axs[0].get_position().x0 + axs[-1].get_position().x1)
    # x in figure units, y in axes units: hangs just below the tick labels and x label
    below_axes = blended_transform_factory(fig.transFigure, axs[len(axs) // 2].transAxes)
    leg = fig.legend(
        handles,
        [STY[m][0] for m in present],
        loc="upper center",
        bbox_to_anchor=(middle, -0.27),
        bbox_transform=below_axes,
        ncol=len(present),
        frameon=False,
        fontsize=13,
        handlelength=1.5,
        columnspacing=1.8,
        handletextpad=0.5,
    )
    if "ours" in present:
        leg.get_texts()[present.index("ours")].set_fontweight("bold")


def result_figure(titles, filename, width=8.6, height=1.95, show_legend=False, show_titles=True):
    fig, axs = plt.subplots(
        1,
        len(titles),
        figsize=(width, height),
        gridspec_kw={"wspace": 0.12},
        squeeze=False,
    )
    axs = axs[0]
    for ax, title in zip(axs, titles):
        curves(ax, title)
        if not show_titles:
            ax.set_title("", loc="left")
    axis_hints(axs)
    if show_legend:
        legend(fig, axs, titles)
    fig.savefig(
        os.path.join(out, filename),
        bbox_inches="tight",
        pad_inches=0.03,
        transparent=True,
    )
    plt.close(fig)


def solution(ax, result, title, ref_label, ref=None, ref_loc="upper right"):
    """Best function of every run (faint) and their mean (bold) against a dotted reference."""
    for x, y in result["runs"]:
        ax.plot(x, y, color=MAROON, lw=1.0, alpha=0.14)
    x, y = result["mean"]
    ax.plot(x, y, color=MAROON, lw=3.2, solid_capstyle="round", zorder=5)
    rx, ry = ref if ref is not None else result["ref"]
    if rx is not None and ry is not None:
        ax.plot(
            rx,
            ry,
            color=INK,
            lw=2.0,
            ls=(0, (1.2, 1.8)),
            zorder=6,
            dash_capstyle="round",
            label=ref_label,
        )
        ax.legend(loc=ref_loc, frameon=False, fontsize=14, handlelength=1.4, borderaxespad=0.1, labelcolor=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, **TITLE)


result_figure(
    ["GramacyLee", "Ackley", "Hartmann", "Rosenbrock", "Michalewicz"],
    "results_ridges.pdf",
    height=2.6,
)
# real-task panels are named by the task cards above them
real_tasks = ["Pendulum", "Pinwheel", "Hopper", "MNIST", "Brachistochrone"]
fig, axs = plt.subplots(1, 5, figsize=(8.6, 2.4), gridspec_kw={"wspace": 0.12})
t_star = cycloid_time()
for ax, title in zip(axs, real_tasks):
    if title == "MNIST":
        curves(ax, title, scale=100)
    elif title == "Brachistochrone":
        curves(ax, title, offset=t_star)
        ax.axhline(t_star, color=INK, lw=1.6, ls=(0, (1.2, 1.8)), zorder=3)
    else:
        curves(ax, title)
    ax.set_title("", loc="left")
axis_hints(axs)
legend(fig, axs, real_tasks)
fig.savefig(
    os.path.join(out, "results_real.pdf"),
    bbox_inches="tight",
    pad_inches=0.03,
    transparent=True,
)
plt.close(fig)

# best track vs the cycloid, best activation vs ReLU
fig, axs = plt.subplots(1, 2, figsize=(8.6, 1.85), gridspec_kw={"wspace": 0.25})
brach = solutions["brachistochrone"]
solution(axs[0], brach, "Brachistochrone track", "cycloid")
if brach.get("ref"):
    rx, ry = brach["ref"]
    axs[0].scatter(
        [rx[0], rx[-1]],
        [ry[0], ry[-1]],
        s=46,
        color=YELLOW,
        edgecolor=INK,
        lw=0.9,
        zorder=7,
    )
xrange = np.linspace(-3, 3, 200)
solution(axs[1], solutions["mnist"], "MNIST activation", "ReLU", (xrange, np.maximum(xrange, 0)), "upper left")
axs[1].axhline(0, color=GRID, lw=1.0, zorder=0)
axs[1].axvline(0, color=GRID, lw=1.0, zorder=0)
fig.savefig(
    os.path.join(out, "results_solutions.pdf"),
    bbox_inches="tight",
    pad_inches=0.03,
    transparent=True,
)
plt.close(fig)
