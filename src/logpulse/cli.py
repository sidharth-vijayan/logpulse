"""LogPulse command-line interface.

Commands stay thin: parse arguments, call the library, render with Rich.
Exit codes: 0 success, 2 usage / config / input errors.
"""

import logging
import time
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, NoReturn

import rich.progress
import typer
from pydantic import ValidationError
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from logpulse.config import Config, ConfigError, ModelConfig, load_config
from logpulse.parsing.formats import BUILTIN_FORMATS
from logpulse.parsing.reader import decode_lines, iter_events, resolve_parser
from logpulse.parsing.templates import TemplateMiner
from logpulse.schema import Level, LogEvent, ParseStats
from logpulse.windows import make_windows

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


def _progress_lines(path: Path) -> Iterator[str]:
    """Lines of ``path`` with a transient progress bar on stderr."""
    with rich.progress.open(
        path, "rb", description=f"Parsing {path.name}", console=err_console, transient=True
    ) as stream:
        yield from decode_lines(stream)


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
    events = iter_events(
        _progress_lines(path),
        parser,
        stats,
        source=path.name,
        max_continuation=config.parsing.multiline_max_lines,
    )
    for event in events:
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


@app.command()
def train(
    path: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Log of (mostly) healthy activity.")
    ],
    fmt: FormatOption = "auto",
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="zscore, iforest or pca (default: from config)."),
    ] = None,
    config_path: ConfigOption = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="Where to save the model.")] = Path(
        "models/model.joblib"
    ),
) -> None:
    """Learn what normal looks like from a log of healthy activity, and save the model."""
    from logpulse import pipeline  # imports scikit-learn: only when a command needs it

    config = _load_config(config_path)
    if model is not None:
        try:
            config.model = ModelConfig.model_validate(
                {**config.model.model_dump(), "detector": model}
            )
        except ValidationError:
            _fail(f"unknown model {model!r}: choose zscore, iforest or pca")
    try:
        parser, _ = resolve_parser(path, fmt, config.parsing)
    except ValueError as e:
        _fail(str(e))

    miner = TemplateMiner(config.parsing)
    stats = ParseStats()
    started = time.perf_counter()
    events = pipeline.mine_events(
        _progress_lines(path),
        parser,
        miner,
        stats,
        source=path.name,
        max_continuation=config.parsing.multiline_max_lines,
    )
    windows = list(make_windows(events, config.windows))
    try:
        bundle = pipeline.train(windows, miner, config, parser.name, path.name)
    except ValueError as e:  # too few windows
        _fail(str(e))
    pipeline.save_bundle(bundle, out)

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("File", Text(str(path)))
    grid.add_row("Format", parser.name)
    grid.add_row("Events", f"{stats.events:,} ({stats.malformed:,} malformed lines skipped)")
    grid.add_row("Windows", f"{len(windows):,} ({pipeline.describe_windows(config.windows)})")
    grid.add_row("Templates", f"{len(bundle.features.template_ids):,}")
    grid.add_row(
        "Detector", f"{bundle.detector.name}, alarm threshold {bundle.detector.threshold:.4g}"
    )
    grid.add_row("Saved to", Text(str(out)))
    grid.add_row("Time", f"{time.perf_counter() - started:.1f} s")
    console.print(Panel(grid, title="Model trained", expand=False))


@app.command()
def benchmark(
    dataset: Annotated[str, typer.Option("--dataset", "-d", help="hdfs or bgl.")],
    data_dir: Annotated[
        Path, typer.Option(help="Where scripts/download_data.py put the data.")
    ] = Path("data"),
    log: Annotated[
        Path | None, typer.Option(help="Use this log instead of the full dataset.")
    ] = None,
    labels: Annotated[Path | None, typer.Option(help="HDFS block labels CSV for --log.")] = None,
    models: Annotated[
        str, typer.Option("--models", "-m", help="Comma-separated detectors.")
    ] = "zscore,iforest,pca",
    config_path: ConfigOption = None,
    results_dir: Annotated[Path, typer.Option(help="Where to write benchmarks.json/.md.")] = Path(
        "results"
    ),
    cache_dir: Annotated[Path, typer.Option(help="Cache for parsed windows.")] = Path("data/cache"),
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Always re-parse.")] = False,
) -> None:
    """Evaluate the detectors on a labelled LogHub dataset and save the metrics to results/."""
    from logpulse import evaluate  # imports scikit-learn: only when a command needs it
    from logpulse.detectors import DETECTORS

    if dataset not in evaluate.DATASETS:
        _fail(f"unknown dataset {dataset!r}: choose {' or '.join(evaluate.DATASETS)}")
    detectors = [m.strip() for m in models.split(",") if m.strip()]
    unknown = sorted(set(detectors) - set(DETECTORS))
    if unknown or not detectors:
        _fail(f"unknown detector(s) {unknown}: choose from {', '.join(DETECTORS)}")
    spec = evaluate.DATASETS[dataset]
    log_path = log or data_dir / spec.log
    labels_path = labels
    if labels_path is None and log is None and spec.labels is not None:
        labels_path = data_dir / spec.labels
    if spec.labels is not None and labels_path is None:
        _fail(f"{dataset} needs block labels: pass --labels with --log")
    for needed in (log_path, labels_path):
        if needed is not None and not needed.is_file():
            _fail(f"{needed} not found: run `python -I scripts/download_data.py` or pass --log")

    config = _load_config(config_path)
    try:
        result = evaluate.run_benchmark(
            dataset,
            log_path,
            labels_path,
            config,
            detectors=detectors,
            cache_dir=None if no_cache else cache_dir,
            lines_of=_progress_lines,
        )
    except ValueError as e:  # e.g. too few normal training windows in a tiny log
        _fail(str(e))
    evaluate.save_results(result, results_dir)

    table = Table(
        title=f"{dataset.upper()}: {result.windowing}",
        caption=(
            f"{result.lines:,} lines, {result.templates:,} templates; {result.train_windows:,} "
            f"normal training windows; {result.test_windows:,} test windows "
            f"({result.test_anomaly_rate:.1%} anomalous)"
        ),
    )
    for column in ("Detector", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "ms/window"):
        table.add_column(column, justify="left" if column == "Detector" else "right")
    for m in result.metrics:
        table.add_row(
            m.detector,
            f"{m.precision:.3f}",
            f"{m.recall:.3f}",
            f"{m.f1:.3f}",
            "n/a" if m.roc_auc is None else f"{m.roc_auc:.3f}",
            "n/a" if m.pr_auc is None else f"{m.pr_auc:.3f}",
            f"{m.latency_ms_p50:.1f} (p95 {m.latency_ms_p95:.1f})",
        )
    console.print(table)
    console.print(Text(f"Saved to {results_dir / 'benchmarks.json'} and benchmarks.md"))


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
