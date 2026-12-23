"""Error to GP targets of the best raw draw and after descent from the best three, per law."""

import json

import numpy as np

from figures.style import BLUE, DATA, LIGHT_BLUE, LIGHT_ORANGE, ORANGE, draw, plt


def figure():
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
    numbers = summary
    return fig, numbers


if __name__ == "__main__":
    draw("reach", figure)
