"""Reproducible LogPulse demo: a synthetic web-service log with a database incident.

    python scripts/demo.py              # writes docs/demo/analyze.txt, analyze.svg, report.html
    python scripts/demo.py OUT_DIR      # somewhere else

Two healthy days (daily traffic curve, the odd slow query) train the model; on the third
day slow queries pile up, the DB connection pool times out, requests fail, a circuit
breaker opens (a message never seen in training), and the service recovers. Logs and the
model go to a temporary folder; only the analyze table (as text and as an SVG screenshot)
and the HTML report are kept.
Everything is seeded, so re-running gives the same files (apart from the "analysed" time
in the report header).
"""

from __future__ import annotations

import argparse
import io
import math
import random
import re
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from rich.console import Console
from typer.testing import CliRunner

from logpulse import cli
from logpulse.cli import app

SEED = 7
TRAIN_START = datetime(2026, 11, 28)
INCIDENT_DAY = datetime(2026, 11, 30)
# Incident timeline on INCIDENT_DAY, in minutes after midnight.
SLOW_FROM = 14 * 60  # slow queries become frequent
POOL_FROM = 14 * 60 + 25  # connection pool starts timing out
BREAKER_AT = 14 * 60 + 40  # circuit breaker opens (never seen in training)
RECOVER_AT = 15 * 60 + 5  # pool recovers, traffic back to normal

CONFIG = """\
windows:
  mode: fixed
  size_seconds: 300
model:
  detector: pca
"""


def _requests_per_minute(minute_of_day: int, rng: random.Random, traffic: float) -> int:
    """Quiet at night, busy in the afternoon, with noise."""
    curve = 0.55 - 0.45 * math.cos(2 * math.pi * (minute_of_day - 120) / 1440)
    return max(1, round(traffic * (4 + 36 * curve) * rng.uniform(0.8, 1.2)))


def _minute(
    minute_of_day: int, rng: random.Random, traffic: float, incident: bool
) -> list[tuple[float, str]]:
    """(second, line) pairs for one minute, sorted by time."""
    out: list[tuple[float, str]] = []

    def add(process: str, level: str, message: str) -> None:
        out.append((rng.uniform(0, 60), f"{process} - {level} - {message}"))

    in_slow = incident and SLOW_FROM <= minute_of_day < RECOVER_AT
    in_pool = incident and POOL_FROM <= minute_of_day < RECOVER_AT
    slow_p = 0.02
    if in_slow:
        slow_p = 0.15 if minute_of_day < POOL_FROM else 0.35
    for _ in range(_requests_per_minute(minute_of_day, rng, traffic)):
        user = rng.randint(1000, 9999)
        if in_pool and rng.random() < 0.5:
            add("app.db", "ERROR", "connection pool timed out after 30 s (20/20 connections busy)")
            add("app.api", "ERROR", f"POST /checkout 503 in {rng.randint(30000, 30100)} ms")
            continue
        if rng.random() < 0.7:
            ms = rng.randint(8, 80) if not in_slow else rng.randint(200, 2500)
            add("app.api", "INFO", f"GET /orders/{rng.randint(1, 99999)} 200 in {ms} ms")
            add("app.db", "INFO", f"query ok rows={rng.randint(1, 50)} in {rng.randint(1, 40)} ms")
        else:
            ms = rng.randint(30, 200) if not in_slow else rng.randint(500, 4000)
            add("app.api", "INFO", f"POST /checkout 201 in {ms} ms")
            add("app.payments", "INFO", f"payment authorised for user {user}")
        if rng.random() < slow_p:
            add("app.db", "WARNING", f"slow query took {rng.randint(800, 6000)} ms: orders by user")
        if rng.random() < 0.05:
            add("app.auth", "INFO", f"user {user} logged in")
        if rng.random() < 0.005:
            add("app.api", "WARNING", f"GET /orders/{rng.randint(1, 99999)} 404 in 3 ms")
    if minute_of_day % 5 == 0:
        add("app.worker", "INFO", f"cache refresh finished in {rng.randint(100, 400)} ms")
    if incident and minute_of_day == BREAKER_AT:
        add("app.api", "CRITICAL", "circuit breaker opened for orders-db after 50 failures")
    if incident and minute_of_day == RECOVER_AT:
        add("app.db", "INFO", "connection pool recovered: 3/20 connections busy")
        add("app.api", "INFO", "circuit breaker closed for orders-db")
    return sorted(out)


def write_log(path: Path, start: datetime, days: int, traffic: float, incident: bool) -> None:
    rng = random.Random(f"{SEED}-{start:%Y%m%d}")  # str seeds are deterministic across runs
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for day in range(days):
            for m in range(1440):
                base = start + timedelta(days=day, minutes=m)
                for second, line in _minute(m, rng, traffic, incident and day == days - 1):
                    ts = base + timedelta(seconds=second)
                    f.write(f"{ts:%Y-%m-%d %H:%M:%S},{ts.microsecond // 1000:03d} - {line}\n")


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _run(args: list[str]) -> str:
    # 100 columns, no colour: plain text that diffs well and renders on GitHub.
    result = CliRunner(env={"COLUMNS": "100", "NO_COLOR": "1"}).invoke(app, args)
    if result.exit_code != 0:
        raise SystemExit(f"logpulse {args[0]} failed:\n{result.output}")
    # Rich picks colours when cli.py is imported, before CliRunner sets NO_COLOR, so a colour
    # terminal (TERM=xterm-256color) still gets escape codes: strip them.
    text = ANSI.sub("", result.stdout)
    return "".join(line.rstrip() + "\n" for line in text.splitlines())


def _screenshot(args: list[str], path: Path) -> None:
    """Run a command with colour and save its output as an SVG terminal screenshot."""
    plain = cli.console
    cli.console = Console(record=True, width=100, force_terminal=True, file=io.StringIO())
    try:
        _run(args)
        cli.console.save_svg(str(path), title="logpulse " + args[0])
    finally:
        cli.console = plain


def run_demo(out_dir: Path, traffic: float = 1.0) -> str:
    """Generate the logs, train, analyse and report. Returns the analyze table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        healthy, incident = tmp / "healthy.log", tmp / "incident.log"
        write_log(healthy, TRAIN_START, days=2, traffic=traffic, incident=False)
        write_log(incident, INCIDENT_DAY, days=1, traffic=traffic, incident=True)
        config, model = tmp / "demo.yaml", tmp / "model.joblib"
        config.write_text(CONFIG, encoding="utf-8")
        _run(["train", str(healthy), "-c", str(config), "-o", str(model)])
        table = _run(["analyze", str(incident), "-m", str(model)])
        _screenshot(["analyze", str(incident), "-m", str(model)], out_dir / "analyze.svg")
        _run(["report", str(incident), "-m", str(model), "-o", str(out_dir / "report.html")])
    (out_dir / "analyze.txt").write_text(table, encoding="utf-8", newline="\n")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("out_dir", nargs="?", type=Path, default=Path("docs/demo"))
    out_dir = parser.parse_args().out_dir
    run_demo(out_dir)
    print(f"Wrote analyze.txt, analyze.svg and report.html to {out_dir}")


if __name__ == "__main__":
    main()
