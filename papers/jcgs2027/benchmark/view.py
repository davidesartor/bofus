"""Interactive view of a sweep, read live from the result files: open the printed URL, Refresh rereads.

    uv run python benchmark/view.py [--results_dir results]    # VS Code forwards the port by itself

Run as a file rather than with -m: importing the benchmark package loads torch, which this does not need.
"""

import argparse
import collections
import datetime
import glob
import gzip
import json
import os
import re
import secrets
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import plotly.offline

PAGE = Path(__file__).with_name("view.html")

Run = tuple[str, str, int]  # target, method, seed


class Results:
    """The runs of a results folder; files are only read again once they change."""

    def __init__(self, results_dir: str):
        self.dir = results_dir
        self.lock = threading.Lock()
        self.cache = {}

    def load(self, path: str) -> dict:
        modified = os.stat(path).st_mtime_ns
        if path not in self.cache or self.cache[path][0] != modified:
            with np.load(path) as r:
                run = {name: r[name] for name in ("y", "wall_time", "eval_time")}
                run |= dict(status=str(r["status"]), optimum=float(r["optimum"]), n_init=int(r["n_init"]))
            self.cache[path] = modified, run
        return self.cache[path][1]

    def saved(self, target: str = "*") -> dict[Run, dict]:
        """Saved runs, of one target or of all."""
        runs = {}
        for path in sorted(glob.glob(f"{self.dir}/{target}/*/seed_*.npz")):
            if not path.endswith(".tmp.npz"):
                *_, name, method, file = path.split("/")
                runs[name, method, int(file[len("seed_") : -len(".npz")])] = self.load(path)
        return runs

    def planned(self) -> set[Run]:
        """Every run named by a job list of benchmark/sweep.sh."""
        lines = (line for path in glob.glob(f"{self.dir}/jobs_*") for line in open(path))
        return {parse_job(line) for line in lines if line.strip()}

    def queued(self) -> dict[Run, str]:
        """Runs held by a Slurm task of benchmark/watch.sh, as running or queued."""
        arrays = {path.rsplit("_", 1)[1]: path for path in glob.glob(f"{self.dir}/.watch/*/array_*")}
        if not arrays:
            return {}
        try:
            squeue = ["squeue", "-h", "-r", "--me", "-o", "%F %K %T"]
            tasks = subprocess.run(squeue, capture_output=True, text=True, timeout=20, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return {}
        runs, jobs = {}, {}
        for array, task, state in map(str.split, tasks.splitlines()):
            if array in arrays:
                if array not in jobs:
                    jobs[array] = Path(arrays[array]).read_text().splitlines()
                runs[parse_job(jobs[array][int(task) - 1])] = "queued" if state == "PENDING" else "running"
        return runs

    def errors(self, stuck: list[Run]) -> list[dict]:
        """Last line of the logs of the stuck runs and of the newest Slurm array's tasks, grouped."""
        logs = [f"{self.dir}/logs/{target}_{method}_{seed}.log" for target, method, seed in stuck]
        tasks = collections.defaultdict(list)
        for path in glob.glob(f"{self.dir}/logs/slurm_*_*.out"):
            tasks[int(path.rsplit("_", 2)[1])].append(path)
        # a newer array without logs yet makes the older ones out of date
        arrays = [int(path.rsplit("_", 1)[1]) for path in glob.glob(f"{self.dir}/.watch/*/array_*")]
        logs += tasks.get(max([*tasks, *arrays], default=0), [])
        groups = collections.defaultdict(list)
        for path in logs:
            if os.path.exists(path) and (message := last_error(Path(path).read_text(errors="replace"))):
                groups[message].append(path)
        ranked = sorted(groups.items(), key=lambda group: -len(group[1]))
        return [
            dict(message=message, count=len(paths), log=paths[0], time=stamp(os.path.getmtime(paths[0])))
            for message, paths in ranked[:8]
        ]

    def summary(self) -> dict:
        """State and best value of every planned or saved run."""
        with self.lock:
            saved, queued = self.saved(), self.queued()
        runs, stuck = [], []
        for run in sorted(self.planned() | set(saved)):
            r = saved.get(run)
            state = r["status"] if r else "missing"
            if state != "complete":
                state = queued.get(run, "stopped" if state == "partial" else state)
            if state in ("failed", "missing"):
                stuck.append(run)
            y = r["y"][np.isfinite(r["y"])] if r else ()
            best = float(np.min(y)) if len(y) else None
            runs.append([*run, state, len(r["y"]) if r else 0, best])
        return dict(dir=os.path.abspath(self.dir), time=stamp(), runs=runs, errors=self.errors(stuck))

    def curves(self, target: str) -> dict:
        """Every evaluation of the target's runs."""
        with self.lock:
            saved = self.saved(glob.escape(target))
        optimum = next((r["optimum"] for r in saved.values() if np.isfinite(r["optimum"])), None)
        runs = [
            dict(method=method, seed=seed, n_init=r["n_init"], y=numbers(r["y"]), wall=numbers(r["wall_time"]),
                 eval=numbers(r["eval_time"]))
            for (_, method, seed), r in saved.items()
        ]  # fmt: skip
        return dict(optimum=optimum, runs=runs)


def parse_job(line: str) -> Run:
    method, target, seed = line.split()
    return target, method, int(seed)


def last_error(log: str) -> str | None:
    """Last line that is not a run's own closing line, without the node's path to the script."""
    lines = [line.strip() for line in log.splitlines()]
    lines = [line for line in lines if line and not re.match(r"(done|FAILED|failed|complete|partial|already complete):", line)]
    return re.sub(r"\S*/slurm_script", "sweep.sh", lines[-1])[:300] if lines else None


def stamp(seconds: float | None = None) -> str:
    when = datetime.datetime.now() if seconds is None else datetime.datetime.fromtimestamp(seconds)
    return when.strftime("%b %d, %H:%M")


def numbers(values: np.ndarray) -> list[float | None]:
    return [float(f"{v:.7g}") if np.isfinite(v) else None for v in values]


def handler(results: Results, token: str) -> type[BaseHTTPRequestHandler]:
    plotly_js = gzip.compress(plotly.offline.get_plotlyjs().encode())

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # other users of a login node can reach the port, not guess the token
            _, given, page, *rest = [*self.path.split("/", 3), "", ""]
            if not secrets.compare_digest(given.encode(), token.encode()):
                self.send_error(404)
            elif page == "":
                self.reply("text/html; charset=utf-8", gzip.compress(PAGE.read_bytes()))
            elif page == "plotly.js":
                self.reply("text/javascript", plotly_js, "max-age=86400")
            elif page == "summary":
                self.reply_json(results.summary())
            elif page == "curves":
                self.reply_json(results.curves(unquote(rest[0])))
            else:
                self.send_error(404)

        def reply_json(self, data: dict) -> None:
            self.reply("application/json", gzip.compress(json.dumps(data, allow_nan=False).encode(), 5))

        def reply(self, kind: str, body: bytes, cache: str = "no-store") -> None:
            self.send_response(200)
            headers = {"Content-Type": kind, "Content-Encoding": "gzip", "Content-Length": len(body), "Cache-Control": cache}
            for name, value in headers.items():
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--port", type=int, default=0, help="default: any free port")
    args = parser.parse_args()
    token = secrets.token_urlsafe(12)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(Results(args.results_dir), token))
    print(f"http://localhost:{server.server_port}/{token}/   (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
