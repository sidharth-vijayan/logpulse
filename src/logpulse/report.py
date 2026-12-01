"""Render an ``AnalysisResult`` as a self-contained HTML page, Markdown or JSON.

HTML charts are inline SVG drawn here, so a report needs no JavaScript, fonts or network.
"""

from __future__ import annotations

import heapq
import math
import re
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Literal

import jinja2
from markupsafe import Markup, escape

from logpulse.config import RiskLevels
from logpulse.schema import RISK_ORDER, AnalysisResult, WindowReport

ReportFormat = Literal["html", "md", "json"]
SUFFIXES: dict[str, ReportFormat] = {".html": "html", ".md": "md", ".json": "json"}
DISCLAIMER = (
    "LogPulse flags unusual log activity and estimates risk with transparent rules; it does "
    "not predict failures. Related events are potential contributing factors, not root causes."
)
TOP_WINDOWS = 10
MAX_BARS = 300  # more windows than this are drawn in groups, one bar per group
TIME = "%Y-%m-%d %H:%M:%S"

# Chart geometry in SVG units: the plot area runs from (X0, Y0) to (X1, Y1).
W, H = 800, 172
X0, X1, Y0, Y1 = 48, 792, 10, 150
_defaults = RiskLevels()
# AnalysisResult does not carry the configured levels, so the bands use the defaults;
# bar colours come from each window's own level.
BANDS = (0, _defaults.moderate, _defaults.high, _defaults.critical, 100)


def render_report(result: AnalysisResult, fmt: ReportFormat) -> str:
    """The report as an HTML page, Markdown or JSON."""
    if fmt == "json":
        return result.model_dump_json(indent=2)
    return _env.get_template(f"report.{fmt}.j2").render(_context(result))


def write_report(result: AnalysisResult, path: Path) -> None:
    """Write the report as UTF-8, in the format named by the suffix: .html, .md or .json."""
    fmt = SUFFIXES.get(path.suffix.lower())
    if fmt is None:
        raise ValueError(f"unsupported report file {path.name!r}: use .html, .md or .json")
    path.write_text(render_report(result, fmt), encoding="utf-8")


def _context(result: AnalysisResult) -> dict[str, object]:
    windows = result.windows
    levels = Counter(w.risk.level for w in windows)
    top = heapq.nlargest(TOP_WINDOWS, windows, key=lambda w: w.risk.score)  # ties: earliest
    starts = [w.start for w in windows if w.start is not None]
    ends = [w.end for w in windows if w.end is not None]
    span = "-"
    if starts and ends:
        first, last = min(starts), max(ends)
        span = f"{_span(first, last)} ({timedelta(seconds=round((last - first).total_seconds()))})"
    return {
        "r": result,
        "total": len(windows),
        "anomalous": sum(w.is_anomaly for w in windows),
        "health": [(level, levels[level]) for level in RISK_ORDER],
        "peak": top[0] if top else None,
        "top": top,
        "span": span,
        "per_bar": math.ceil(len(windows) / MAX_BARS),
    }


# --- formatting filters -------------------------------------------------------------------


def _num(x: float) -> str:
    """1234 -> '1,234', 35.0 -> '35', 12.345 -> '12.3', 0.01234 -> '0.0123'."""
    if float(x).is_integer():
        return f"{int(x):,}"
    return f"{x:,.1f}" if abs(x) >= 10 else f"{x:.3g}"


def _dt(value: datetime | None) -> str:
    return "-" if value is None else f"{value:{TIME}}"


def _span(start: datetime, end: datetime) -> str:
    """'2026-11-30 10:00:00 to 10:05:00'; the end's date is shown only when it differs."""
    end_format = "%H:%M:%S" if end.date() == start.date() else TIME
    return f"{start:{TIME}} to {end:{end_format}}"


def _label(w: WindowReport) -> str:
    """A time window's range; a session's key, plus its time range when known."""
    if w.start is None or w.end is None:
        return w.key
    span = _span(w.start, w.end)
    return span if w.key == w.start.isoformat(sep=" ") else f"{w.key} ({span})"


_MD_SYNTAX = re.compile(r"([\\`*<>\[\]|])")


def _md(text: str) -> str:
    """Text for a Markdown heading or table cell: one line, with \\ ` * < > [ ] | escaped so it
    cannot inject HTML, links or images, or split a cell."""
    return _MD_SYNTAX.sub(r"\\\1", " ".join(text.split()))


def _code(text: str) -> str:
    """Log text as a Markdown code span, so masks like <IP> and <*> show as written."""
    text = " ".join(text.split())
    if not text:
        return ""
    fence = "`" * (max(map(len, re.findall("`+", text)), default=0) + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}".replace("|", r"\|")  # GFM: \| works in code too


# --- charts -------------------------------------------------------------------------------


def _risk_chart(windows: list[WindowReport]) -> Markup:
    """Risk score per window, coloured by level, over faint bands for the default levels."""
    marks = [f'<text x="{X0 - 6}" y="{Y0 + 4}" text-anchor="end">100</text>']
    for level, (low, high) in zip(RISK_ORDER, pairwise(BANDS), strict=True):
        top, bottom = _y(high, 100), _y(low, 100)
        marks.append(
            f'<rect class="band {level}" x="{X0}" y="{top:.1f}" width="{X1 - X0}" '
            f'height="{bottom - top:.1f}"/>'
            f'<text x="{X0 - 6}" y="{bottom + 4:.1f}" text-anchor="end">{low}</text>'
        )
    for x, width, w in _bars(windows, lambda w: w.risk.score):
        tip = escape(f"{_label(w)}: risk {w.risk.score} {w.risk.level}")
        top = _y(w.risk.score, 100)
        marks.append(f"<g><title>{tip}</title>{_rect(w.risk.level, x, top, width, Y1 - top)}</g>")
    return _svg("Risk score per window", windows, marks)


def _events_chart(windows: list[WindowReport]) -> Markup:
    """Errors (bottom) and warnings (stacked on top) per window."""
    most = max(w.errors + w.warnings for w in windows) or 1
    marks = [
        f'<line x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}"/>',
        f'<text x="{X0 - 6}" y="{Y0 + 4}" text-anchor="end">{most:,}</text>',
        f'<text x="{X0 - 6}" y="{Y1 + 4}" text-anchor="end">0</text>',
    ]
    for x, width, w in _bars(windows, lambda w: w.errors + w.warnings):
        tip = escape(f"{_label(w)}: {w.errors:,} errors, {w.warnings:,} warnings")
        errors_top, warnings_top = _y(w.errors, most), _y(w.errors + w.warnings, most)
        marks.append(
            f"<g><title>{tip}</title>{_rect('err', x, errors_top, width, Y1 - errors_top)}"
            f"{_rect('warn', x, warnings_top, width, errors_top - warnings_top)}</g>"
        )
    return _svg("Errors and warnings per window", windows, marks)


def _bars(
    windows: list[WindowReport], key: Callable[[WindowReport], float]
) -> Iterator[tuple[float, float, WindowReport]]:
    """(x, width, window) per bar for a non-empty list of windows.

    Consecutive windows are grouped so there are at most MAX_BARS bars; each bar shows its
    group's highest window by ``key``, so short spikes stay visible.
    """
    size = math.ceil(len(windows) / MAX_BARS)
    groups = [windows[i : i + size] for i in range(0, len(windows), size)]
    slot = (X1 - X0) / len(groups)
    width = min(slot * 0.8, 24)
    for i, group in enumerate(groups):
        yield X0 + i * slot + (slot - width) / 2, width, max(group, key=key)


def _y(value: float, top: float) -> float:
    return Y1 - value / top * (Y1 - Y0)


def _rect(cls: str, x: float, y: float, width: float, height: float) -> str:
    return (
        f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}"/>'
    )


def _svg(label: str, windows: list[WindowReport], marks: list[str]) -> Markup:
    """An <svg> holding ``marks``, with the first and last window's start under the x axis."""
    first, last = (_dt(w.start) if w.start else w.key for w in (windows[0], windows[-1]))
    axis = f'<line x1="{X0}" y1="{Y1}" x2="{X1}" y2="{Y1}"/>'
    axis += f'<text x="{X0}" y="{H - 6}">{escape(first)}</text>'
    if len(windows) > 1:
        axis += f'<text x="{X1}" y="{H - 6}" text-anchor="end">{escape(last)}</text>'
    return Markup(
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{label}">'
        f"{''.join(marks)}{axis}</svg>"
    )


_env = jinja2.Environment(
    loader=jinja2.PackageLoader("logpulse", "templates"),
    autoescape=jinja2.select_autoescape(["html.j2"]),  # log text is untrusted
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
    undefined=jinja2.StrictUndefined,
)
_env.filters.update(num=_num, dt=_dt, label=_label, md=_md, code=_code)
_env.globals.update(
    disclaimer=DISCLAIMER,
    thresholds=BANDS[1:-1],
    risk_chart=_risk_chart,
    events_chart=_events_chart,
)
