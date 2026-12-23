"""What the parameter distance misses: saturation in a centre shift, and relabelled atoms."""

import numpy as np

from figures.style import BLUE, DATA, INK, NAVY, REFERENCE, draw, plt


def figure():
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
    numbers = dict(
        saturation={k: float(data[f"shift_{k}"].max()) for k, *_ in curves},
        pairs_parameter=np.percentile(data["pairs_parameter"], [0, 50, 100]).tolist(),
        pairs_l2=np.percentile(data["pairs_l2"], [0, 50, 100]).tolist(),
        relabelled_parameter=np.percentile(
            data["relabelled_parameter"], [0, 50, 100]
        ).tolist(),
        relabelled_l2_max=float(data["relabelled_l2"].max()),
        correlation=float(np.corrcoef(data["pairs_parameter"], data["pairs_l2"])[0, 1]),
    )
    return fig, numbers


if __name__ == "__main__":
    draw("geometry", figure)
