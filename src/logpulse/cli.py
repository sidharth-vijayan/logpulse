"""LogPulse command-line interface.

Commands stay thin: parse arguments, call the library, render with Rich.
Exit codes: 0 success; 1 `analyze --fail-on LEVEL` and some window reached LEVEL;
2 usage, config or input errors.
"""

import importlib.util
import io
import logging
import math
import sys
import threading
import time
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import rich.progress
import typer
from pydantic import ValidationError
from rich.console import Console, Group
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from logpulse.config import Config, ConfigError, ModelConfig, WindowConfig, load_config
from logpulse.parsing.formats import BUILTIN_FORMATS, LineParser, get_parser
from logpulse.parsing.reader import decode_lines, iter_events, resolve_parser
from logpulse.parsing.templates import TemplateMiner
from logpulse.schema import (
    RISK_ORDER,
    AnalysisResult,
    Level,
    LogEvent,
    ParseStats,
    RiskLevel,
    WindowReport,
)
from logpulse.windows import make_windows

if TYPE_CHECKING:
    from logpulse.pipeline import ModelBundle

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

RISK_STYLES = {
    RiskLevel.LOW: "green",
    RiskLevel.MODERATE: "yellow",
    RiskLevel.HIGH: "dark_orange",
    RiskLevel.CRITICAL: "bold red",
}
HONESTY = (
    "LogPulse flags unusual activity and scores risk with transparent rules; it does not "
    "predict failures. Related events are potential contributing factors, not root causes."
)

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", exists=True, dir_okay=False, help="YAML config file."),
]
FormatOption = Annotated[
    str,
    typer.Option("--format", "-f", help=f"auto, {FORMAT_NAMES}, or a custom format name."),
]
ModelOption = Annotated[
    Path,
    typer.Option(
        "--model-path", "-m", exists=True, dir_okay=False, help="Model saved by `logpulse train`."
    ),
]
ModelFormatOption = Annotated[
    str,
    typer.Option("--format", "-f", help="Log format; default: the one the model was trained on."),
]
WindowOption = Annotated[
    int | None,
    typer.Option(min=1, help="Window size in seconds (default: as trained; others uncalibrated)."),
]
ThresholdOption = Annotated[
    float | None, typer.Option(help="Override the model's alarm threshold.")
]


NO_WINDOWS = (
    "events were parsed but none fell into a window: time windows need timestamps "
    "(check the format), session windows need lines matching session_key"
)


def _check_output(path: Path) -> None:
    """Fail before the slow part, not after it, when ``path`` can't be written."""
    if path.is_dir():
        _fail(f"{path} is a directory: give a file name")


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
    # Log text can hold characters the console encoding can't show (cp1252 on Windows):
    # print a replacement character instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")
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

    _check_output(out)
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
    if stats.events and not windows:
        _fail(NO_WINDOWS)
    try:
        bundle = pipeline.train(windows, miner, config, parser.name, path.name)
    except ValueError as e:  # too few windows
        _fail(str(e))
    bundle.trained_on["sha256"] = pipeline.file_sha256(path)
    try:
        pipeline.save_bundle(bundle, out)
    except OSError as e:
        _fail(f"cannot save the model to {out}: {e}")

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("File", Text(str(path)))
    grid.add_row("Format", Text(parser.name))
    grid.add_row("Events", f"{stats.events:,} ({stats.malformed:,} malformed lines skipped)")
    grid.add_row("Windows", Text(f"{len(windows):,} ({pipeline.describe_windows(config.windows)})"))
    grid.add_row("Templates", f"{len(bundle.features.template_ids):,}")
    grid.add_row(
        "Detector", f"{bundle.detector.name}, alarm threshold {bundle.detector.threshold:.4g}"
    )
    grid.add_row("Saved to", Text(f"{out} (model card: {pipeline.card_path(out).name})"))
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
    track: Annotated[
        bool, typer.Option("--track", help="Also log the runs to MLflow (needs logpulse[mlops]).")
    ] = False,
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

    if track and importlib.util.find_spec("mlflow") is None:
        _fail("--track needs MLflow: pip install -e '.[mlops]'")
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
        title=Text(f"{dataset.upper()}: {result.windowing}"),
        caption=(
            f"{result.lines:,} lines, {result.templates:,} templates; {result.train_windows:,} "
            f"normal training windows; {result.test_windows:,} test windows "
            f"({result.test_anomaly_rate:.1%} anomalous)"
        ),
    )
    columns = ("Detector", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Oracle F1*")
    for column in (*columns, "ms/window"):
        table.add_column(column, justify="left" if column == "Detector" else "right")
    for m in result.metrics:
        table.add_row(
            m.detector,
            f"{m.precision:.3f}",
            f"{m.recall:.3f}",
            f"{m.f1:.3f}",
            "n/a" if m.roc_auc is None else f"{m.roc_auc:.3f}",
            "n/a" if m.pr_auc is None else f"{m.pr_auc:.3f}",
            "n/a" if m.best_f1_oracle is None else f"{m.best_f1_oracle:.3f}",
            f"{m.latency_ms_p50:.1f} (p95 {m.latency_ms_p95:.1f})",
        )
    table.caption = (
        f"{table.caption}\n* threshold picked with the test labels: reference only, not achievable"
    )
    console.print(table)
    console.print(Text(f"Saved to {results_dir / 'benchmarks.json'} and benchmarks.md"))
    if track:
        from logpulse import tracking
        from logpulse.pipeline import file_sha256

        inputs = {"log": log_path} | ({"labels": labels_path} if labels_path else {})
        hashes = {name: file_sha256(p) for name, p in inputs.items()}
        runs = tracking.log_benchmark(result, config, hashes, results_dir)
        console.print(Text(f"Logged {len(runs)} MLflow runs to experiment {tracking.EXPERIMENT!r}"))


def _prepare(
    path: Path, model_path: Path, fmt: str, config_path: Path | None, window: int | None
) -> tuple["ModelBundle", Config, LineParser]:
    """Load a model and work out the settings and parser for scoring new logs with it."""
    from logpulse import pipeline

    try:
        bundle = pipeline.load_bundle(model_path)
    except Exception as e:  # unpickling fails in many ways; all mean "not a usable model"
        _fail(f"cannot load model {model_path}: {e}")
    config = _load_config(config_path) if config_path else bundle.config
    if window is not None and bundle.config.windows.mode == "session":
        _fail("--window does not apply: the model groups events into sessions")
    if window is not None and window != bundle.config.windows.size_seconds:
        trained = pipeline.describe_windows(bundle.config.windows)
        try:
            bundle.config.windows = WindowConfig.model_validate(
                {**bundle.config.windows.model_dump(), "size_seconds": window}
            )
        except ValidationError:
            step = bundle.config.windows.step_seconds
            _fail(f"--window {window}: must be a multiple of the model's {step} s window step")
        err_console.print(
            Text(
                f"warning: the model was trained on {trained}; "
                f"scores for {window} s windows are not calibrated",
                style="yellow",
            )
        )
    name = bundle.format if fmt == "model" else fmt
    try:
        parser = (
            resolve_parser(path, "auto", bundle.config.parsing)[0]
            if name == "auto"
            else get_parser(name, bundle.config.parsing)
        )
    except (ValueError, OSError) as e:
        _fail(str(e))
    return bundle, config, parser


def _run_analysis(
    path: Path,
    model_path: Path,
    fmt: str,
    config_path: Path | None,
    window: int | None,
    threshold: float | None,
) -> AnalysisResult:
    from logpulse import analysis

    if threshold is not None and not math.isfinite(threshold):
        _fail(f"--threshold must be a finite number, got {threshold}")
    bundle, config, parser = _prepare(path, model_path, fmt, config_path, window)
    result = analysis.analyze(_progress_lines(path), path.name, parser, bundle, config, threshold)
    if result.parse.events and not result.windows:  # a clean "nothing risky" would be a lie
        _fail(NO_WINDOWS)
    return result


def _risk_option(value: str | None) -> RiskLevel | None:
    if value is None:
        return None
    try:
        level = RiskLevel(value.upper())
    except ValueError:
        level = RiskLevel.LOW
    if level is not RiskLevel.LOW:  # LOW would match every window
        return level
    _fail(f"unknown level {value!r}: choose MODERATE, HIGH or CRITICAL")


@app.command()
def analyze(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Log file to analyse.")],
    model_path: ModelOption,
    fmt: ModelFormatOption = "model",
    window: WindowOption = None,
    threshold: ThresholdOption = None,
    output: Annotated[str, typer.Option("--output", "-o", help="table or json.")] = "table",
    top: Annotated[int, typer.Option(min=1, help="How many risky windows to list.")] = 5,
    fail_on: Annotated[
        str | None,
        typer.Option(help="Exit with code 1 if a window reaches this level (for scripts/CI)."),
    ] = None,
    config_path: ConfigOption = None,
) -> None:
    """Score a log with a trained model: overall risk, the riskiest windows, and why."""
    if output not in ("table", "json"):
        _fail(f"--output must be table or json, not {output!r}")
    fail_level = _risk_option(fail_on)
    result = _run_analysis(path, model_path, fmt, config_path, window, threshold)
    if output == "json":
        typer.echo(result.model_dump_json(indent=2))
    else:
        _print_analysis(result, top)
    if fail_level is not None and any(
        RISK_ORDER.index(w.risk.level) >= RISK_ORDER.index(fail_level) for w in result.windows
    ):
        raise typer.Exit(code=1)


@app.command()
def report(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Log file to analyse.")],
    model_path: ModelOption,
    output: Annotated[
        Path, typer.Option("--output", "-o", help="report.html, report.md or report.json.")
    ] = Path("report.html"),
    fmt: ModelFormatOption = "model",
    window: WindowOption = None,
    threshold: ThresholdOption = None,
    config_path: ConfigOption = None,
) -> None:
    """Analyse a log and write a full report: self-contained HTML with charts, Markdown or JSON."""
    from logpulse.report import write_report

    if output.suffix.lower() not in (".html", ".md", ".json"):
        _fail("--output must end in .html, .md or .json")
    _check_output(output)
    if not output.parent.is_dir():
        _fail(f"folder {output.parent} does not exist")
    result = _run_analysis(path, model_path, fmt, config_path, window, threshold)
    try:
        write_report(result, output)
    except OSError as e:
        _fail(f"cannot write {output}: {e}")
    peak = max(result.windows, key=lambda w: w.risk.score, default=None)
    summary = f"peak risk {peak.risk.score}/100 {peak.risk.level}" if peak else "no windows"
    console.print(Text(f"Report written to {output}: {len(result.windows):,} windows, {summary}."))


@app.command()
def watch(
    path: Annotated[
        Path, typer.Argument(dir_okay=False, help="Log file to follow; it may not exist yet.")
    ],
    model_path: ModelOption,
    fmt: ModelFormatOption = "model",
    from_start: Annotated[
        bool, typer.Option("--from-start", help="Score what's already in the file first.")
    ] = False,
    config_path: ConfigOption = None,
) -> None:
    """Follow a growing log (like tail -f) and alert on risky windows. Stop with Ctrl+C."""
    from logpulse import analysis, pipeline
    from logpulse.watch import AlertGate, follow

    bundle, config, parser = _prepare(path, model_path, fmt, config_path, window=None)
    windows = bundle.config.windows
    if windows.mode == "session":
        idle = config.windows.session_idle_seconds
        if idle is None:
            _fail(
                "watch on a session model needs windows.session_idle_seconds in the config: "
                "otherwise sessions only end with the input"
            )
        windows = windows.model_copy(update={"session_idle_seconds": idle})
    analyzer = analysis.Analyzer(bundle, config)
    gate = AlertGate(config.watch.cooldown_seconds)
    alert_from = RISK_ORDER.index(RiskLevel(config.watch.alert_level))
    stats = ParseStats()
    stop = threading.Event()
    lines = follow(path, poll_seconds=config.watch.poll_seconds, from_start=from_start, stop=stop)
    events = pipeline.mine_events(
        lines,
        parser,
        analyzer.miner,
        stats,
        source=path.name,
        max_continuation=bundle.config.parsing.multiline_max_lines,
    )
    console.print(
        Text(
            f"Watching {path} with {bundle.detector.name} on "
            f"{pipeline.describe_windows(windows)}; alerting at "
            f"{config.watch.alert_level} and above. Ctrl+C to stop.",
            style="bold",
        )
    )
    scored = alerts = 0
    try:
        for window in make_windows(events, windows):
            scored += 1
            result = analyzer.report(window)
            if RISK_ORDER.index(result.risk.level) >= alert_from and gate.allow(
                _alert_key(result), result.risk.level
            ):
                alerts += 1
                console.print(_alert(result))
    except KeyboardInterrupt:
        pass  # Ctrl+C is the normal way to stop watching
    finally:
        stop.set()
    console.print(
        Text(
            f"Stopped: {scored:,} windows scored, {alerts:,} alerts, "
            f"{stats.malformed:,} malformed lines skipped."
        )
    )


def _when(w: WindowReport) -> str:
    if w.start is None or w.end is None:
        return w.key
    span = f"{w.start:%Y-%m-%d %H:%M:%S} to {w.end:%H:%M:%S}"
    return span if w.key.startswith(str(w.start.year)) else f"{w.key} ({span})"


def _print_analysis(result: AnalysisResult, top: int) -> None:
    ranked = sorted(result.windows, key=lambda w: w.risk.score, reverse=True)
    counts = dict.fromkeys(RISK_ORDER, 0)
    for w in result.windows:
        counts[w.risk.level] += 1
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("File", Text(result.source))
    grid.add_row(
        "Model", Text(f"{result.detector}, threshold {result.threshold:.4g}; {result.windowing}")
    )
    grid.add_row(
        "Events", f"{result.parse.events:,} ({result.parse.malformed:,} malformed lines skipped)"
    )
    anomalous = sum(w.is_anomaly for w in result.windows)
    grid.add_row("Windows", f"{len(result.windows):,} scored, {anomalous:,} anomalous")
    grid.add_row(
        "Risk levels",
        Text.assemble(*((f"{lvl} {counts[lvl]}   ", RISK_STYLES[lvl]) for lvl in RISK_ORDER)),
    )
    if ranked:
        peak = ranked[0]
        grid.add_row(
            "Peak risk",
            Text.assemble(
                (f"{peak.risk.score}/100 {peak.risk.level}", RISK_STYLES[peak.risk.level]),
                f"  {_when(peak)}",
            ),
        )
    console.print(Panel(grid, title="Analysis", expand=False))

    risky = [w for w in result.riskiest(top) if w.risk.level is not RiskLevel.LOW]
    if not risky:
        console.print(Text("No window rose above LOW risk.", style="green"))
    else:
        table = Table(title=f"Riskiest windows (top {len(risky)})", title_justify="left")
        for column in ("Window", "Risk", "Level", "Anomaly", "Errors", "Main signals"):
            table.add_column(column)
        for w in risky:
            signals = ", ".join(f"{c.signal} +{c.points:g}" for c in w.risk.breakdown if c.points)
            table.add_row(
                Text(_when(w)),
                str(w.risk.score),
                Text(w.risk.level, style=RISK_STYLES[w.risk.level]),
                "yes" if w.is_anomaly else "no",
                f"{w.errors}/{w.total}",
                Text(signals),
            )
        console.print(table)
        console.print(Panel(_details(risky[0]), title=Text(f"Riskiest window: {_when(risky[0])}")))
    console.print(Text(HONESTY, style="dim"))


def _details(w: WindowReport) -> Group:
    why = Table(title="Why this score", title_justify="left")
    for column in ("Signal", "Points", "Detail"):
        why.add_column(column)
    for c in w.risk.breakdown:
        if c.points:
            why.add_row(c.signal, f"{c.points:g} / {c.max_points:g}", Text(c.detail))
    parts: list[Table | Text] = [why]
    e = w.explanation
    if e is not None and e.top_templates:
        unusual = Table(title="Most unusual templates", title_justify="left")
        for column in ("Template", "Count", "Expected"):
            unusual.add_column(column)
        for d in e.top_templates:
            label = Text(d.template).append("  (never seen in training)" if d.unseen else "")
            unusual.add_row(label, str(d.count), f"{d.expected:.1f}")
        parts.append(unusual)
    if e is not None and e.related_events:
        related = Table(title="Potential contributing factors", title_justify="left")
        for column in ("When", "Time", "Level", "Service", "Message"):
            related.add_column(column)
        for ev in e.related_events[:5]:
            related.add_row(
                ev.when,
                f"{ev.timestamp:%H:%M:%S}" if ev.timestamp else "-",
                Text(ev.level, style=LEVEL_STYLES[ev.level]),
                Text(ev.service or "-"),
                Text(ev.message + (f"  (x{ev.repeats})" if ev.repeats > 1 else "")),
            )
        parts.append(related)
    if e is not None and e.recommendations:
        parts.append(Text("Suggestions:\n" + "\n".join(f"  - {s}" for s in e.recommendations)))
    return Group(*parts)


def _alert_key(report: WindowReport) -> str:
    """Alerts about the same leading template count as "the same thing" for the cooldown."""
    top = report.explanation.top_templates if report.explanation else []
    return f"template:{top[0].template_id}" if top else "window"


def _alert(report: WindowReport) -> Panel:
    level = report.risk.level
    return Panel(
        _details(report),
        title=Text(f"{level} {report.risk.score}/100: {_when(report)}"),
        border_style=RISK_STYLES[level],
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
