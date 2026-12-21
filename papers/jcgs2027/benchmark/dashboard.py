"""One self-contained HTML page from summarize's tables: curves per target grouped by suite, tables below."""

import html
import json
import os

import numpy as np
import pandas as pd
import plotly.offline

# categorical slots in fixed order (dataviz reference palette), light and dark steps; past eight is gray
SERIES_LIGHT = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
SERIES_DARK = [
    "#338ced",
    "#e76624",
    "#00a888",
    "#d28e05",
    "#e24d8b",
    "#0aac23",
    "#9887ef",
    "#eb6263",
]
OTHER = "#9c9c9c"

STYLE = """
:root{color-scheme:light dark;--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--line:#e7e7e7;
--axis:#c2c2c2;--good:#e6f6e9;--warn:#fef4dc;--bad:#fde7e7}
@media (prefers-color-scheme:dark){:root{--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
--line:#303030;--axis:#474747;--good:#12361a;--warn:#3d3110;--bad:#3f1818}}
body{font:14px system-ui,sans-serif;color:var(--ink);background:var(--page);margin:0;padding:20px 24px}
main{max-width:1400px;margin:auto}
header{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 16px}
h1{font-size:18px;margin:0}h2{font-size:14px;margin:24px 0 8px;color:var(--ink2);font-weight:600;
text-transform:uppercase;letter-spacing:.04em}
.sub{color:var(--ink2)}.issue{color:var(--ink2);font-size:13px;margin:4px 0 0}
.controls{position:sticky;top:0;z-index:2;background:var(--page);display:flex;flex-wrap:wrap;gap:8px 20px;
align-items:center;padding:10px 0;border-bottom:1px solid var(--line)}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border:1px solid var(--line);
border-radius:999px;background:var(--surface);color:var(--ink);cursor:pointer;font:inherit;font-size:13px}
.chip.off{opacity:.35}.swatch{width:10px;height:10px;border-radius:2px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden}
.seg button{border:0;background:var(--surface);color:var(--ink2);font:inherit;font-size:13px;padding:3px 10px;
cursor:pointer}.seg button.on{background:var(--line);color:var(--ink)}
.label{color:var(--ink2);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(560px,1fr));gap:12px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.card h3{font-size:14px;margin:0;font-weight:600}.card .meta{color:var(--ink2);font-size:12px}
.plot{height:300px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}
td,th{padding:3px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--ink2);font-weight:500}td:first-child,th:first-child{text-align:left}
td.complete{background:var(--good)}td.partial{background:var(--warn)}td.failed{background:var(--bad)}
td.best{font-weight:700}
details{margin-top:8px}details.section{margin-top:16px}details.section>summary h2{display:inline;margin:0}details summary{cursor:pointer;color:var(--ink2);padding:4px 0}
.tables{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start}.tables .card{overflow-x:auto}
"""

SCRIPT = """
const D = __DATA__;
const saved = (() => { try { return JSON.parse(localStorage.getItem("jcgs-dashboard")) || {}; } catch { return {}; } })();
const state = {hidden: new Set(saved.hidden || []), seeds: !!saved.seeds, x: saved.x || "n",
  time: saved.time || "step", closed: new Set(saved.closed || [])};
const save = () => { try { localStorage.setItem("jcgs-dashboard",
  JSON.stringify({hidden: [...state.hidden], seeds: state.seeds, x: state.x, time: state.time, closed: [...state.closed]})); } catch {} };
const dark = matchMedia("(prefers-color-scheme: dark)");
const color = m => (dark.matches ? D.dark : D.light)[m];
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

function traces(t) {
  const out = [];
  for (const m of D.methods) {
    const c = t.curves[m];
    if (!c) continue;
    const x = state.x === "n" ? c.n : c.wall, visible = !state.hidden.has(m), col = color(m);
    if (state.seeds) {
      out.push({x: state.x === "n" ? c.pts.n : c.pts.wall, y: c.pts.y, mode: "markers", type: "scattergl",
        marker: {color: col, size: 4, opacity: 0.25}, hoverinfo: "skip", showlegend: false, visible});
      for (const s of c.seeds) out.push({x: state.x === "n" ? s.n : s.wall, y: s.y, mode: "lines",
        line: {color: col, width: 1}, opacity: 0.35, hoverinfo: "skip", showlegend: false, visible});
    } else {
      out.push({x: x.concat([...x].reverse()), y: c.q75.concat([...c.q25].reverse()), fill: "toself",
        fillcolor: col, opacity: 0.15, line: {width: 0}, hoverinfo: "skip", showlegend: false, visible});
    }
    out.push({x, y: c.q50, mode: "lines", name: m, line: {color: col, width: 2}, visible,
      hovertemplate: m + ": %{y:.4g}<extra></extra>"});
  }
  return out;
}

function layout(t) {
  const ink2 = css("--ink2"), line = css("--line"), axis = css("--axis");
  const ax = {gridcolor: line, linecolor: axis, tickcolor: axis, zeroline: false, color: ink2};
  return {paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: {color: ink2, size: 12},
    margin: {l: 56, r: 8, t: 8, b: 36}, showlegend: false, hovermode: "x unified",
    hoverlabel: {bgcolor: css("--surface"), bordercolor: line, font: {color: css("--ink")}},
    xaxis: {...ax, showgrid: false, type: state.x === "n" ? "linear" : "log", title: {text: state.x === "n" ? "evaluations" : "wall time (s)"},
      showspikes: true, spikemode: "across", spikethickness: 1, spikecolor: axis, spikedash: "solid"},
    yaxis: {...ax, type: t.log ? "log" : "linear", title: {text: t.value}}};
}

function timingTraces(t) {
  const out = [];
  for (const m of D.methods) {
    const c = t.steps[state.time][m];
    if (!c) continue;
    const visible = !state.hidden.has(m), col = color(m);
    out.push({x: c.n.concat([...c.n].reverse()), y: c.q75.concat([...c.q25].reverse()), fill: "toself",
      fillcolor: col, opacity: 0.15, line: {width: 0}, hoverinfo: "skip", showlegend: false, visible});
    out.push({x: c.n, y: c.q50, mode: "lines", name: m, line: {color: col, width: 2}, visible,
      hovertemplate: m + ": %{y:.3s}s<extra></extra>"});
  }
  return out;
}

function timingLayout() {
  const ink2 = css("--ink2"), line = css("--line"), axis = css("--axis");
  const ax = {gridcolor: line, linecolor: axis, tickcolor: axis, zeroline: false, color: ink2};
  return {paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: {color: ink2, size: 12},
    margin: {l: 56, r: 8, t: 8, b: 36}, showlegend: false, hovermode: "x unified",
    hoverlabel: {bgcolor: css("--surface"), bordercolor: line, font: {color: css("--ink")}},
    xaxis: {...ax, showgrid: false, title: {text: "observations"}},
    yaxis: {...ax, type: "log", title: {text: state.time + " time per step (s)"}}};
}

function outputTraces(o) {
  const out = [{x: o.x, y: o.reference, mode: "lines", name: "reference",
    line: {color: css("--ink"), width: 2, dash: "dash"}, hovertemplate: "reference: %{y:.3f}<extra></extra>"}];
  for (const m of D.methods) {
    const c = o.curves[m];
    if (!c) continue;
    out.push({x: o.x, y: c.f, mode: "lines", name: m, visible: !state.hidden.has(m),
      line: {color: color(m), width: 2},
      hovertemplate: `${m} (seed ${c.seed}, y ${c.y.toPrecision(3)}): %{y:.3f}<extra></extra>`});
  }
  return out;
}

function outputLayout() {
  const ink2 = css("--ink2"), line = css("--line"), axis = css("--axis");
  const ax = {gridcolor: line, linecolor: axis, tickcolor: axis, zeroline: false, color: ink2};
  return {paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: {color: ink2, size: 12},
    margin: {l: 56, r: 8, t: 8, b: 36}, showlegend: false, hovermode: "x unified",
    hoverlabel: {bgcolor: css("--surface"), bordercolor: line, font: {color: css("--ink")}},
    xaxis: {...ax, showgrid: false, title: {text: "x"}}, yaxis: {...ax, title: {text: "tanh f(x)"}}};
}

function draw() {
  save();
  for (const o of D.outputs) Plotly.react("out-" + o.id, outputTraces(o), outputLayout(),
    {displayModeBar: false, responsive: true});
  for (const t of D.timing) Plotly.react("time-" + t.id, timingTraces(t), timingLayout(),
    {displayModeBar: false, responsive: true});
  for (const t of D.targets) Plotly.react("plot-" + t.id, traces(t), layout(t),
    {displayModeBar: false, responsive: true});
  document.querySelectorAll(".chip[data-m]").forEach(b => {
    b.classList.toggle("off", state.hidden.has(b.dataset.m));
    b.querySelector(".swatch").style.background = color(b.dataset.m);
  });
  document.querySelectorAll(".seg button").forEach(b =>
    b.classList.toggle("on", String(state[b.dataset.k]) === b.dataset.v));
}

document.querySelectorAll(".chip[data-m]").forEach(b => b.onclick = () => {
  const m = b.dataset.m;
  state.hidden.has(m) ? state.hidden.delete(m) : state.hidden.add(m);
  draw();
});
document.querySelectorAll(".seg button").forEach(b => b.onclick = () => {
  state[b.dataset.k] = b.dataset.k === "seeds" ? b.dataset.v === "true" : b.dataset.v;
  draw();
});
document.querySelectorAll("details.section").forEach(d => {
  if (state.closed.has(d.dataset.s)) d.open = false;
  d.addEventListener("toggle", () => {
    d.open ? state.closed.delete(d.dataset.s) : state.closed.add(d.dataset.s);
    save();
    // plots drawn while collapsed have no width
    if (d.open) d.querySelectorAll(".js-plotly-plot").forEach(p => Plotly.Plots.resize(p));
  });
});
dark.addEventListener("change", draw);
draw();
"""


SUITES = ["Projection", "Ridge", "Control"]


def suite(target: str) -> str:
    if target.endswith("_projection"):
        return "Projection"
    return "Ridge" if target.endswith("_ridge") else "Control"


def target_payload(t: pd.DataFrame, methods: list[str]) -> dict:
    """Quartiles of best-so-far per evaluation for each method, plus raw seed curves; regret if known."""
    value = "regret" if t["regret"].notna().all() else "best"
    curves = {}
    for method in methods:
        tm = t[t["method"] == method]
        if tm.empty:
            continue
        by_n = tm.groupby("n")
        q = by_n[value].quantile([0.25, 0.5, 0.75]).unstack()
        # every evaluation on the plotted scale, drawn in seed mode
        finite = tm[np.isfinite(tm["y"])]
        raw = finite["y"] - (finite["best"] - finite["regret"]) if value == "regret" else finite["y"]
        curves[method] = dict(
            pts=dict(
                n=finite["n"].tolist(),
                wall=finite["wall_time"].round(2).tolist(),
                y=raw.round(6).tolist(),
            ),
            n=q.index.tolist(),
            wall=by_n["wall_time"].median().round(2).tolist(),
            q25=q[0.25].tolist(),
            q50=q[0.5].tolist(),
            q75=q[0.75].tolist(),
            seeds=[
                dict(
                    n=ts["n"].tolist(),
                    wall=ts["wall_time"].round(2).tolist(),
                    y=ts[value].tolist(),
                )
                for _, ts in tm.groupby("seed")
            ],
        )
    return dict(
        value=value, log=bool(value == "regret" and (t[value] > 0).all()), curves=curves
    )


def method_header(methods: list[str]) -> str:
    return "".join(f"<th>{html.escape(m)}</th>" for m in methods)


def status_table(runs: pd.DataFrame, methods: list[str]) -> str:
    rows = []
    for target, t in runs.groupby("target"):
        cells = []
        for method in methods:
            group = t[t["method"] == method]
            if group.empty:
                cells.append("<td></td>")
                continue
            counts = group["status"].value_counts()
            state = (
                "failed"
                if counts.get("failed", 0)
                else "partial" if counts.get("partial", 0) else "complete"
            )
            icon = {"complete": "✓", "partial": "◐", "failed": "✕"}[state]
            cells.append(
                f'<td class="{state}">{icon} {counts.get("complete", 0)}/{len(group)}</td>'
            )
        rows.append(f"<tr><td>{html.escape(target)}</td>{''.join(cells)}</tr>")
    return f"<table><tr><th>target</th>{method_header(methods)}</tr>{''.join(rows)}</table>"


def duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.3g} ms"
    if seconds < 60:
        return f"{seconds:.3g} s"
    return f"{seconds / 60:.3g} min" if seconds < 3600 else f"{seconds / 3600:.3g} h"


def median_table(medians: pd.DataFrame, fmt=lambda v: f"{v:.4g}") -> str:
    """Target rows by method columns, lowest per row in bold."""
    rows = []
    for target, row in medians.iterrows():
        best = row.min()
        cells = "".join(
            (
                "<td></td>"
                if np.isnan(v)
                else f'<td class="{"best" if v == best else ""}">{fmt(v)}</td>'
            )
            for v in row
        )
        rows.append(f"<tr><td>{html.escape(target)}</td>{cells}</tr>")
    return f"<table><tr><th>target</th>{method_header(list(medians.columns))}</tr>{''.join(rows)}</table>"


def per_target(df: pd.DataFrame, column: str, methods: list[str]) -> pd.DataFrame:
    return (
        df.groupby(["target", "method"])[column]
        .median()
        .unstack("method")
        .reindex(columns=methods)
    )


PHASES = {"step": None, "fit": "fit_time", "acquisition": "acquisition_time"}


def step_time(traces: pd.DataFrame) -> pd.DataFrame:
    """Per evaluation after the initial design, the wall time since the previous one minus the
    objective's time (step), and the fit and acquisition times the method logged (NaN where none)."""
    t = traces.sort_values(["target", "method", "seed", "n"])
    gap = t.groupby(["target", "method", "seed"])["wall_time"].diff().fillna(t["wall_time"])
    step = gap - t["eval_time"]
    phases = {
        phase: t[column] if column in t else np.nan
        for phase, column in PHASES.items()
        if column is not None
    }
    # resumed segments restart the clock: drop the negative steps there
    steps = t[["target", "method", "seed", "n"]].assign(step=step.where(step > 0), **phases)
    return steps[~t["design"]]


def step_payload(steps: pd.DataFrame) -> dict:
    """Per phase (step, fit, acquisition) and method, quartiles over seeds at each number of
    observations."""
    return {phase: phase_payload(steps, phase) for phase in PHASES}


def phase_payload(steps: pd.DataFrame, column: str) -> dict:
    out = {}
    for method, g in steps.dropna(subset=[column]).groupby("method"):
        q = g.groupby("n")[column].quantile([0.25, 0.5, 0.75]).unstack()
        out[method] = dict(
            n=q.index.tolist(),
            q25=q[0.25].round(6).tolist(),
            q50=q[0.5].round(6).tolist(),
            q75=q[0.75].round(6).tolist(),
        )
    return out


def optimizer_time(steps: pd.DataFrame) -> pd.DataFrame:
    """Per run, the mean step time after the initial design."""
    runs = steps.groupby(["target", "method", "seed"])["step"].mean()
    return runs.rename("overhead").reset_index()


def rank_table(runs: pd.DataFrame, methods: list[str]) -> str:
    """Mean over targets of each method's rank by median final best, auc and wall time."""
    rows = []
    for label, column in [
        ("final best", "final_best"),
        ("auc", "auc"),
        ("wall time", "wall_time"),
    ]:
        medians = per_target(runs, column, methods)
        mean_rank = medians.rank(axis=1).mean()
        best = mean_rank.min()
        cells = "".join(
            f'<td class="{"best" if v == best else ""}">{v:.2f}</td>' for v in mean_rank
        )
        rows.append(f"<tr><td>{label}</td>{cells}</tr>")
    return f"<table><tr><th>mean rank by</th>{method_header(methods)}</tr>{''.join(rows)}</table>"


def issues(runs: pd.DataFrame) -> str:
    """One line listing the target/method pairs that are still live or have failed seeds."""
    bad = (
        runs[runs["status"] != "complete"]
        .groupby(["target", "method", "status"])
        .size()
    )
    if bad.empty:
        return ""
    items = [f"{t}/{m} {c} {s}" for (t, m, s), c in bad.items()]
    return f"<p class='issue'>not complete: {html.escape(', '.join(items))}</p>"


def section(name: str, inner: str) -> str:
    return f"<details class='section' data-s='{name}' open><summary><h2>{name}</h2></summary>{inner}</details>"


def write(
    path: str,
    traces: pd.DataFrame,
    runs: pd.DataFrame,
    stamp: str,
    refresh: float | None = None,
    outputs: dict | None = None,
) -> None:
    # "ours" first so it keeps the first color whatever else ran
    methods = sorted(
        dict.fromkeys(runs["method"]), key=lambda m: (not m.startswith("ours"), m)
    )
    slot = {m: i for i, m in enumerate(methods)}
    targets = sorted(
        traces["target"].unique(), key=lambda t: (SUITES.index(suite(t)), t)
    )
    data = dict(
        methods=methods,
        light={
            m: SERIES_LIGHT[i] if i < len(SERIES_LIGHT) else OTHER
            for m, i in slot.items()
        },
        dark={
            m: SERIES_DARK[i] if i < len(SERIES_DARK) else OTHER
            for m, i in slot.items()
        },
        targets=[
            dict(id=i, **target_payload(traces[traces["target"] == t], methods))
            for i, t in enumerate(targets)
        ],
    )
    steps = step_time(traces)
    overhead = optimizer_time(steps)
    # pooled over targets: one curve per method
    data["timing"] = [dict(id=0, steps=step_payload(steps))]
    outputs = outputs or {}
    data["outputs"] = [dict(id=i, **o) for i, o in enumerate(outputs.values())]
    output_cards = "".join(
        f"<div class='card'><h3>{html.escape(t)}</h3>"
        "<div class='meta'>tanh f of each method's best candidate, median seed · dashed = reference</div>"
        f"<div class='plot' id='out-{i}'></div></div>"
        for i, t in enumerate(outputs)
    )
    output_section = section("Best candidates", f"<div class='grid'>{output_cards}</div>") if outputs else ""
    timing_cards = (
        "<div class='card'><h3>all targets</h3>"
        "<div class='meta'>median, IQR over targets and seeds · initial design excluded</div>"
        "<div class='plot' id='time-0'></div></div>"
    )

    sections = []
    for name in dict.fromkeys(suite(t) for t in targets):
        cards = []
        for i, target in enumerate(targets):
            if suite(target) != name:
                continue
            r = runs[runs["target"] == target]
            meta = f"{data['targets'][i]['value']} · {len(r)} runs, n≤{r['n'].max()}"
            cards.append(
                f"<div class='card'><h3>{html.escape(target)}</h3><div class='meta'>{meta}</div>"
                f"<div class='plot' id='plot-{i}'></div></div>"
            )
        sections.append(section(name, f"<div class='grid'>{''.join(cards)}</div>"))

    chips = "".join(
        f"<button class='chip' data-m='{html.escape(m)}'><span class='swatch'></span>"
        f"{html.escape(m)}</button>"
        for m in methods
    )
    controls = (
        f"<div class='controls'>{chips}"
        "<span class='label'>spread</span><span class='seg'>"
        "<button data-k='seeds' data-v='false'>IQR</button><button data-k='seeds' data-v='true'>seeds</button>"
        "</span><span class='label'>x</span><span class='seg'>"
        "<button data-k='x' data-v='n'>evaluations</button><button data-k='x' data-v='wall'>wall time</button>"
        "</span></div>"
    )
    counts = runs["status"].value_counts()
    header = (
        f"<header><h1>jcgs2027 benchmark</h1><span class='sub'>{html.escape(stamp)} · {len(runs)} runs: "
        f"{counts.get('complete', 0)} complete, {counts.get('partial', 0)} live, "
        f"{counts.get('failed', 0)} failed</span></header>{issues(runs)}"
    )
    table = runs.sort_values(["target", "method", "seed"])[
        [
            "target",
            "method",
            "seed",
            "status",
            "n",
            "final_best",
            "final_regret",
            "auc",
            "wall_time",
        ]
    ]
    tables = (
        "<div class='tables'>"
        f"<div class='card'>{rank_table(runs, methods)}</div></div>"
        "<details><summary>median wall time per run</summary>"
        f"<div class='card'>{median_table(per_target(runs, 'wall_time', methods), duration)}</div></details>"
        "<details><summary>median step time after the initial design, pooled over targets</summary>"
        f"<div class='card'>{median_table(per_target(overhead.assign(target='all targets'), 'overhead', methods), duration)}</div></details>"
        "<details><summary>median final best per target</summary>"
        f"<div class='card'>{median_table(per_target(runs, 'final_best', methods))}</div></details>"
        "<details><summary>status per target (complete / seeds)</summary>"
        f"<div class='card'>{status_table(runs, methods)}</div></details>"
        "<details><summary>all runs</summary><div class='card'>"
        f"{table.to_html(index=False, float_format='%.4g', border=0)}</div></details>"
    )
    tables = section("Summary", tables)
    timing_controls = (
        "<div class='meta'><span class='seg'>"
        + "".join(f"<button data-k='time' data-v='{p}'>{p}</button>" for p in PHASES)
        + "</span> step: wall time between evaluations minus objective time ·"
        " fit, acquisition: as the method logs them (none for random search)</div>"
    )
    timing = section("Timing", f"{timing_controls}<div class='grid'>{timing_cards}</div>")
    script = SCRIPT.replace(
        "__DATA__", json.dumps(data, allow_nan=True).replace("NaN", "null")
    )
    body = f"<main>{header}{controls}{''.join(sections)}{output_section}{timing}{tables}</main><script>{script}</script>"

    js = plotly.offline.get_plotlyjs()
    reload = f"<meta http-equiv='refresh' content='{refresh:.0f}'>" if refresh else ""
    page = (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'>{reload}<title>jcgs2027 benchmark</title>"
        f"<style>{STYLE}</style><script>{js}</script></head><body>{body}</body></html>"
    )
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        f.write(page)
    os.replace(tmp, path)
