"""Look of the study figures, and draw(), which saves one with its quoted numbers.

Each figure is one script: uv run python -m figures.<name> reads studies/data and writes
latex/figures/<pdf name>.pdf and its entry of latex/figures/studies.json.
"""

import json
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PAPER = Path(__file__).resolve().parents[1]
FIGURES = PAPER / "latex/figures"
DATA = PAPER / "studies/data"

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


def draw(name: str, figure: Callable[[], tuple[plt.Figure, dict | list]]):
    """Save figure() as name.pdf and its numbers under name in studies.json."""
    style()
    fig, numbers = figure()
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)
    path = FIGURES / "studies.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(saved | {name: numbers}, indent=1))
    print(name, json.dumps(numbers, indent=1))
