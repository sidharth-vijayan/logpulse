"""Benchmark the detectors on LogHub's labelled HDFS_v1 and BGL datasets.

Protocol (test labels are used for scoring only, never for training or thresholds):
- windows are kept in time order; the first TRAIN_SHARE form the training period, the rest
  the test set;
- detectors are fitted on the *normal* windows of the training period (semi-supervised, as
  when you train on a period known to be healthy);
- the alarm threshold is a quantile of out-of-fold training scores (pipeline.fit_detector);
- Drain3 templates are mined over the whole file in one pass, which uses no labels.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

from logpulse.config import Config, WindowConfig
from logpulse.detectors import DETECTORS, Detector
from logpulse.features import FeatureSpace
from logpulse.parsing.formats import get_parser
from logpulse.parsing.reader import read_lines
from logpulse.parsing.templates import TemplateMiner
from logpulse.pipeline import describe_windows, fit_detector, mine_events
from logpulse.schema import ParseStats
from logpulse.windows import Window, make_windows

TRAIN_SHARE = 0.6
CACHE_VERSION = 1  # bump when parsing or windowing changes what a cached window contains


@dataclass(frozen=True)
class DatasetSpec:
    log: str  # relative to the data directory
    labels: str | None  # block labels CSV; None when labels are inside the log (BGL)
    format: str
    windows: WindowConfig


DATASETS = {
    "hdfs": DatasetSpec(
        log="HDFS_v1/HDFS.log",
        labels="HDFS_v1/preprocessed/anomaly_label.csv",
        format="hdfs",
        windows=WindowConfig(mode="session"),
    ),
    "bgl": DatasetSpec(
        log="BGL/BGL.log",
        labels=None,
        format="bgl",
        windows=WindowConfig(mode="sliding", size_seconds=3600, step_seconds=1800),
    ),
}


class DetectorMetrics(BaseModel):
    detector: str
    precision: float
    recall: float
    f1: float
    roc_auc: float | None  # None when the test set holds only one class
    pr_auc: float | None
    # F1 at the best threshold picked *with the test labels*: an upper bound showing how much
    # is lost to threshold choice, not a result the tool could achieve in practice.
    best_f1_oracle: float | None
    threshold: float
    fit_seconds: float
    latency_ms_p50: float  # featurise + score one window, as in live monitoring
    latency_ms_p95: float


class BenchmarkResult(BaseModel):
    dataset: str
    windowing: str
    lines: int
    templates: int
    train_windows: int  # normal training-period windows used to fit and calibrate
    test_windows: int
    test_anomaly_rate: float
    parse_seconds: float | None  # None when windows came from the cache
    metrics: list[DetectorMetrics]
    created: datetime
    environment: dict[str, str]


def load_windows(
    log: Path,
    spec: DatasetSpec,
    config: Config,
    cache_dir: Path | None,
    lines_of: Callable[[Path], Iterable[str]] = read_lines,
) -> tuple[list[Window], ParseStats, int, float | None]:
    """Parse ``log`` into windows, or reuse a cache keyed on the file and the parsing config."""
    stat = log.stat()
    key_parts = [
        CACHE_VERSION,
        str(log.resolve()),
        stat.st_size,
        stat.st_mtime_ns,
        config.parsing.model_dump(mode="json"),
        spec.windows.model_dump(mode="json"),
    ]
    key = hashlib.sha256(json.dumps(key_parts).encode()).hexdigest()[:16]
    cache = cache_dir / f"{log.stem}-{key}.joblib" if cache_dir else None
    if cache is not None and cache.exists():
        windows, stats, n_templates = joblib.load(cache)
        return windows, stats, n_templates, None

    started = perf_counter()
    miner = TemplateMiner(config.parsing)
    stats = ParseStats()
    events = mine_events(
        lines_of(log),
        get_parser(spec.format, config.parsing),
        miner,
        stats,
        source=log.name,
        max_continuation=config.parsing.multiline_max_lines,
    )
    windows = list(make_windows(events, spec.windows))
    # ponytail: notable events are kept while windowing, then dropped; the benchmark
    # doesn't explain windows. Add a keep_notable switch to windowing if memory gets tight.
    for window in windows:
        window.notable = []
    n_templates = len(miner.templates())
    elapsed = perf_counter() - started
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump((windows, stats, n_templates), cache)
    return windows, stats, n_templates, elapsed


def window_labels(windows: Sequence[Window], labels_file: Path | None) -> NDArray[np.bool_]:
    """True for anomalous windows: any labelled line (BGL) or an anomalous block (HDFS)."""
    if labels_file is None:
        return np.array([w.labelled > 0 for w in windows], dtype=bool)
    with labels_file.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not {"BlockId", "Label"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{labels_file}: expected columns BlockId and Label")
        anomalous = {row["BlockId"] for row in reader if row["Label"] == "Anomaly"}
    return np.array([w.key in anomalous for w in windows], dtype=bool)


def latency_ms(
    space: FeatureSpace, detector: Detector, windows: Sequence[Window], samples: int = 200
) -> tuple[float, float]:
    """p50 / p95 time to featurise and score one window at a time (the live-monitoring path)."""
    step = max(1, len(windows) // samples)
    timings = []
    for window in windows[::step][:samples]:
        started = perf_counter()
        detector.score(space.transform([window]))
        timings.append((perf_counter() - started) * 1000)
    if not timings:
        return 0.0, 0.0
    return float(np.percentile(timings, 50)), float(np.percentile(timings, 95))


def run_benchmark(
    dataset: str,
    log: Path,
    labels: Path | None,
    config: Config,
    *,
    detectors: Sequence[str] = tuple(DETECTORS),
    cache_dir: Path | None = None,
    lines_of: Callable[[Path], Iterable[str]] = read_lines,
) -> BenchmarkResult:
    spec = DATASETS[dataset]
    windows, stats, n_templates, parse_seconds = load_windows(
        log, spec, config, cache_dir, lines_of
    )
    y = window_labels(windows, labels)
    n_train = int(len(windows) * TRAIN_SHARE)
    train_rows = np.flatnonzero(~y[:n_train])
    space = FeatureSpace.fit(
        (windows[i] for i in train_rows), sessions=spec.windows.mode == "session"
    )
    X = space.transform(windows)  # all windows, in order, so "burst" sees real history
    X_train, X_test, y_test = X[train_rows], X[n_train:], y[n_train:]
    both_classes = 0 < y_test.sum() < len(y_test)

    metrics = []
    for name in detectors:
        started = perf_counter()
        model = config.model
        detector = fit_detector(X_train, name, model.threshold_quantile, model.threshold_mads)
        fit_seconds = perf_counter() - started
        assert detector.threshold is not None
        scores = detector.score(X_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, scores > detector.threshold, average="binary", zero_division=0
        )
        p50, p95 = latency_ms(space, detector, windows[n_train:])
        metrics.append(
            DetectorMetrics(
                detector=name,
                precision=float(precision),
                recall=float(recall),
                f1=float(f1),
                roc_auc=float(roc_auc_score(y_test, scores)) if both_classes else None,
                pr_auc=float(average_precision_score(y_test, scores)) if both_classes else None,
                best_f1_oracle=_best_f1(y_test, scores) if both_classes else None,
                threshold=detector.threshold,
                fit_seconds=round(fit_seconds, 3),
                latency_ms_p50=round(p50, 3),
                latency_ms_p95=round(p95, 3),
            )
        )
    return BenchmarkResult(
        dataset=dataset,
        windowing=describe_windows(spec.windows),
        lines=stats.lines,
        templates=n_templates,
        train_windows=len(train_rows),
        test_windows=len(y_test),
        test_anomaly_rate=float(y_test.mean()) if len(y_test) else 0.0,
        parse_seconds=None if parse_seconds is None else round(parse_seconds, 1),
        metrics=metrics,
        created=datetime.now().replace(microsecond=0),
        environment={
            "python": platform.python_version(),
            "scikit-learn": version("scikit-learn"),
            "logpulse": version("logpulse"),
            "os": platform.platform(terse=True),
        },
    )


def _best_f1(y: NDArray[np.bool_], scores: NDArray[np.float64]) -> float:
    precision, recall, _ = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(f1.max())


PROTOCOL = (
    "Chronological split: the first 60% of windows are the training period, the rest the test "
    "set. Detectors are fitted on the normal windows of the training period; the alarm "
    "threshold is the 99th percentile of out-of-fold scores on those windows. Test labels are "
    "only used to compute these metrics. Latency = featurise + score one window."
)


def save_results(result: BenchmarkResult, results_dir: Path) -> None:
    """Merge ``result`` into results/benchmarks.json and regenerate results/benchmarks.md."""
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "benchmarks.json"
    data: dict[str, Any] = (
        json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    )
    data[result.dataset] = result.model_dump(mode="json")
    json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (results_dir / "benchmarks.md").write_text(markdown(data), encoding="utf-8")


def markdown(data: dict[str, Any]) -> str:
    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    lines = ["# Benchmarks", "", "Generated by `logpulse benchmark`. " + PROTOCOL, ""]
    for name in sorted(data):
        r = BenchmarkResult.model_validate(data[name])
        lines += [
            f"## {r.dataset.upper()}: {r.windowing}",
            "",
            f"{r.lines:,} lines, {r.templates:,} templates. {r.train_windows:,} normal training "
            f"windows; {r.test_windows:,} test windows, {r.test_anomaly_rate:.1%} anomalous. "
            f"Run {r.created:%Y-%m-%d} on Python {r.environment.get('python', '?')}.",
            "",
            "| Detector | Precision | Recall | F1 | ROC-AUC | PR-AUC | Best F1 (oracle) "
            "| Latency p50 / p95 (ms) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for m in r.metrics:
            lines.append(
                f"| {m.detector} | {m.precision:.3f} | {m.recall:.3f} | {m.f1:.3f} | "
                f"{fmt(m.roc_auc)} | {fmt(m.pr_auc)} | {fmt(m.best_f1_oracle)} | "
                f"{m.latency_ms_p50:.1f} / {m.latency_ms_p95:.1f} |"
            )
        lines.append("")
    lines.append(
        "Best F1 (oracle) uses the test labels to pick the threshold: it shows how much is lost "
        "to the label-free threshold, and is not a result the tool can reach in practice."
    )
    lines.append("")
    return "\n".join(lines)
