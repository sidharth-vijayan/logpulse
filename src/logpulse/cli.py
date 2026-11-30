"""LogPulse command-line interface.

Commands stay thin: parse arguments, call the library, render with Rich.
Exit codes: 0 success, 2 usage / config / input errors.
"""

import logging
import time
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, NoReturn

import rich.progress
import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from logpulse.config import Config, ConfigError, load_config
from logpulse.parsing.formats import BUILTIN_FORMATS
from logpulse.parsing.reader import decode_lines, iter_events, resolve_parser
from logpulse.parsing.templates import TemplateMiner
from logpulse.schema import Level, LogEvent, ParseStats

app = typer.Typer(
    help="Find unusual stretches of log activity and explain why they look risky.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)

FORMAT_NAMES = ", ".join([*(spec.name for spec in BUILTIN_FORMATS), "json"])
LEVEL_STYLES = {
    Level.DEBUG: "dim",
    Level.INFO: "green",
    Level.WARN: "yellow",
    Level.ERROR: "red",
    Level.CRITICAL: "bold white on red",
    Level.UNKNOWN: "dim",
}

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", exists=True, dir_okay=False, help="YAML config file."),
]
FormatOption = Annotated[
    str,
    typer.Option("--format", "-f", help=f"auto, {FORMAT_NAMES}, or a custom format name."),
]


def _fail(message: str) -> NoReturn:
    err_console.print(Text.assemble(("error: ", "bold red"), message))
    raise typer.Exit(code=2)


def _load_config(path: Path | None) -> Config:
    try:
        return load_config(path)
    except ConfigError as e:
        _fail(str(e))


def _show_version(value: bool) -> None:
    if value:
        console.print(f"logpulse {version('logpulse')}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show debug logs.")] = False,
    _version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_show_version, is_eager=True, help="Show version and exit."
        ),
    ] = False,
) -> None:
    """LogPulse: log anomaly detection with explainable risk scores."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=err_console, show_path=False)],
        force=True,
    )


@app.command()
def parse(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Log file to parse.")],
    fmt: FormatOption = "auto",
    config_path: ConfigOption = None,
    limit: Annotated[int, typer.Option("--limit", "-n", min=0, help="Sample events to show.")] = 10,
    top: Annotated[int, typer.Option(min=0, help="Most frequent templates to show.")] = 10,
) -> None:
    """Parse a log file and show what LogPulse sees: format, events, templates, bad lines."""
    config = _load_config(config_path)
    try:
        parser, match_rate = resolve_parser(path, fmt, config.parsing)
    except ValueError as e:  # unknown format name, or nothing detected
        _fail(str(e))

    miner = TemplateMiner(config.parsing)
    stats = ParseStats()
    sample: list[LogEvent] = []
    started = time.perf_counter()
    with rich.progress.open(
        path, "rb", description=f"Parsing {path.name}", console=err_console, transient=True
    ) as stream:
        lines = decode_lines(stream)
        max_continuation = config.parsing.multiline_max_lines
        for event in iter_events(
            lines, parser, stats, source=path.name, max_continuation=max_continuation
        ):
            keep = len(sample) < limit
            miner.add(event, with_params=keep)
            if keep:
                sample.append(event)
    elapsed = time.perf_counter() - started

    templates = miner.templates()
    detected = parser.name
    if match_rate is not None:
        detected += f" (auto-detected: parses {match_rate:.0%} of sampled lines)"
    console.print(_summary(path, detected, stats, len(templates), elapsed))
    if sample:
        console.print(_events_table(sample))
    if templates and top:
        console.print(_templates_table(templates, top, stats.events))
    if stats.malformed:
        console.print(_malformed_table(stats))
    if not stats.events:
        err_console.print(
            "[yellow]warning:[/] no events parsed. Is this the right --format?", highlight=False
        )


def _summary(
    path: Path, detected: str, stats: ParseStats, n_templates: int, elapsed: float
) -> Panel:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    events = f"{stats.events:,}"
    if stats.continuation:
        events += f" (+{stats.continuation:,} continuation lines attached)"
    malformed = f"{stats.malformed:,} skipped" if stats.malformed else "0"
    if stats.truncated:
        malformed += f", {stats.truncated:,} continuation lines over the limit dropped"
    grid.add_row("File", Text(str(path)))
    grid.add_row("Format", Text(detected))
    grid.add_row("Lines", f"{stats.lines:,} ({stats.blank:,} blank)")
    grid.add_row("Events", events)
    grid.add_row("Malformed", Text(malformed, style="yellow" if stats.malformed else ""))
    grid.add_row("Templates", f"{n_templates:,}")
    grid.add_row("Speed", f"{stats.lines / max(elapsed, 1e-9):,.0f} lines/s ({elapsed:.1f} s)")
    return Panel(grid, title="Parse summary", expand=False)


def _events_table(events: list[LogEvent]) -> Table:
    table = Table(title="Sample events", title_justify="left")
    table.add_column("Line", justify="right")
    table.add_column("Time", no_wrap=True)
    table.add_column("Level")
    table.add_column("Tpl", justify="right")
    table.add_column("Message", no_wrap=True, overflow="ellipsis")
    for e in events:
        table.add_row(
            str(e.line_no),
            e.timestamp.isoformat(sep=" ") if e.timestamp else "-",
            Text(e.level, style=LEVEL_STYLES[e.level]),
            str(e.template_id),
            Text(e.message.partition("\n")[0]),
        )
    return table


def _templates_table(templates: dict[int, tuple[str, int]], top: int, total: int) -> Table:
    ranked = sorted(templates.items(), key=lambda item: item[1][1], reverse=True)[:top]
    table = Table(
        title=f"Top {len(ranked)} templates (of {len(templates):,})", title_justify="left"
    )
    table.add_column("Tpl", justify="right")
    table.add_column("Count", justify="right")
    table.add_column("Share", justify="right")
    table.add_column("Template")
    for template_id, (text, count) in ranked:
        share = f"{count / total:.1%}" if total else "-"
        table.add_row(str(template_id), f"{count:,}", share, Text(text))
    return table


def _malformed_table(stats: ParseStats) -> Table:
    shown = len(stats.malformed_examples)
    title = f"{stats.malformed:,} malformed lines skipped (first {shown} shown)"
    table = Table(title=title, title_justify="left", title_style="yellow")
    table.add_column("Line", justify="right")
    table.add_column("Text", no_wrap=True, overflow="ellipsis")
    for example in stats.malformed_examples:
        table.add_row(str(example.line_no), Text(example.text))
    return table
