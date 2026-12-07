"""Figures and tables of the main comparison (E1) and computation (E4) from summarize's parquet.

    uv run python -m benchmark.summarize --results_dir results/jcgs2027
    uv run python -m benchmark.figures --results_dir results/jcgs2027 [--methods ours fixed_ard ...]

Writes into {results_dir}/figures/:
- curves.pdf/png: best-so-far value per target (median and interquartile band over seeds),
  normalized per target to [0, 1] between the best and the worst value any run reached;
- results.tex: per target, the median [IQR] final normalized value of every method, and every
  method's mean rank over targets (rank of its median within the target, 1 = best);
- timings.tex: median seconds per evaluation of the target and of the method itself
  (everything between two evaluations: model fit and acquisition), and per run in total.
Targets without a known optimum (the control tasks) have no regret: everything is reported
on the normalized best-so-far value instead (lower is better).
"""

import argparse
import os

import numpy as np
import pandas as pd

# reference categorical palette (dataviz skill) in fixed order, then gray for the rest
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#a05ee0", "#e0457b", "#5c6bc0", "#8d6e63"]
INK, MUTED = "#1f1f1f", "#6b6b6b"

# names shown in figures and tables; results folders keep the METHODS keys
DISPLAY = {"ours": "ALGA"}


def display(method: str) -> str:
    return DISPLAY.get(method, method.replace("ours_", "ALGA, "))


def quartiles(x: pd.Series) -> tuple[float, float, float]:
    return tuple(float(v) for v in np.nanpercentile(x, [25, 50, 75]))


def curves(traces: pd.DataFrame, methods: list[str], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5})
    targets = sorted(traces["target"].unique())
    cols = min(3, len(targets))
    rows = -(-len(targets) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.4 * rows), squeeze=False)
    for ax, target in zip(axes.ravel(), targets):
        t = traces[traces["target"] == target]
        for i, method in enumerate(methods):
            g = t[t["method"] == method].groupby("n")["best_normalized"]
            if not len(g):
                continue
            color = PALETTE[i] if i < len(PALETTE) else MUTED
            q = g.quantile([0.25, 0.5, 0.75]).unstack()
            ax.plot(q.index, q[0.5], color=color, label=display(method))
            ax.fill_between(q.index, q[0.25], q[0.75], color=color, alpha=0.15, linewidth=0)
        ax.set(title=target, xlabel="evaluations", ylabel="normalized best so far")
        ax.title.set_size(8)
    for ax in axes.ravel()[len(targets):]:
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6), frameon=False)
    fig.tight_layout(rect=(0, 0.06 + 0.02 * (len(labels) > 6), 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=200)


def results_table(runs: pd.DataFrame, methods: list[str]) -> str:
    # final normalized value: the last point of each run's normalized trace
    targets = sorted(runs["target"].unique())
    medians = runs.groupby(["target", "method"])["final_normalized"].median().unstack()
    ranks = medians.rank(axis=1).reindex(columns=methods)
    lines = ["\\begin{tabular}{l" + "c" * (len(targets) + 1) + "}", "\\toprule",
             "Method & " + " & ".join(t.replace("_", "\\_") for t in targets) + " & Mean rank \\\\", "\\midrule"]
    best = medians.reindex(columns=methods).idxmin(axis=1)
    for method in methods:
        cells = []
        for target in targets:
            r = runs[(runs["target"] == target) & (runs["method"] == method)]["final_normalized"]
            if not len(r):
                cells.append("--")
                continue
            lo, mid, hi = quartiles(r)
            cell = f"{mid:.3f} [{lo:.3f}, {hi:.3f}]"
            cells.append(f"$\\mathbf{{{cell}}}$" if best.get(target) == method else f"${cell}$")
        rank = ranks[method].mean() if method in ranks else np.nan
        lines.append(f"{display(method).replace('_', chr(92) + '_')} & " + " & ".join(cells) + f" & {rank:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def timings_table(traces: pd.DataFrame, methods: list[str]) -> str:
    t = traces.sort_values(["target", "method", "seed", "n"]).copy()
    step = t.groupby(["target", "method", "seed"])["wall_time"].diff().fillna(t["wall_time"])
    t["method_time"] = (step - t["eval_time"]).clip(lower=0)
    per_eval = t.groupby("method")[["eval_time", "method_time"]].median()
    per_run = t.groupby(["method", "target", "seed"])["wall_time"].max().groupby("method").median()
    lines = ["\\begin{tabular}{lccc}", "\\toprule",
             "Method & Target s/eval & Method s/eval & Run total (s) \\\\", "\\midrule"]
    for method in methods:
        if method not in per_eval.index:
            continue
        e, m = per_eval.loc[method]
        lines.append(f"{display(method).replace('_', chr(92) + '_')} & {e:.3g} & {m:.3g} & {per_run[method]:.0f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results/jcgs2027")
    parser.add_argument("--methods", nargs="*", help="methods to show, in this order (default: all, sorted)")
    args = parser.parse_args()
    traces = pd.read_parquet(f"{args.results_dir}/traces.parquet")
    runs = pd.read_parquet(f"{args.results_dir}/runs.parquet")
    methods = args.methods or sorted(runs["method"].unique())
    last = traces.sort_values("n").groupby(["target", "method", "seed"])["best_normalized"].last()
    runs = runs.join(last.rename("final_normalized"), on=["target", "method", "seed"])

    out = f"{args.results_dir}/figures"
    os.makedirs(out, exist_ok=True)
    curves(traces, methods, f"{out}/curves")
    with open(f"{out}/results.tex", "w") as fh:
        fh.write(results_table(runs, methods) + "\n")
    with open(f"{out}/timings.tex", "w") as fh:
        fh.write(timings_table(traces, methods) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
