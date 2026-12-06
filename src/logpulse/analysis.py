"""Scoring new logs with a trained model: window -> anomaly score -> risk -> explanation.

Batch ``analyze`` / ``report`` and live ``watch`` all push windows through
``Analyzer.report`` one at a time, so a live alert and a batch report about the same window
agree.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable
from datetime import datetime, timedelta

from logpulse.config import Config
from logpulse.explain import explain_window
from logpulse.features import BURST_LOOKBACK
from logpulse.parsing.formats import LineParser
from logpulse.parsing.templates import TemplateMiner
from logpulse.pipeline import ModelBundle, describe_windows, mine_events
from logpulse.risk import WindowSignals, score_risk
from logpulse.schema import AnalysisResult, LogEvent, ParseStats, RiskLevel, WindowReport
from logpulse.windows import Window, make_windows

RECENT_NOTABLE = 2000  # warning-or-worse events remembered for "related events before"


class Analyzer:
    """Stateful scorer: remembers recent windows (for burst and anomaly runs) and recent
    warnings (for "what happened before")."""

    def __init__(
        self, bundle: ModelBundle, config: Config | None = None, threshold: float | None = None
    ) -> None:
        self.bundle = bundle
        # Parsing and windowing must match training, so they always come from the bundle;
        # risk, explain and watch settings may come from the current config.
        self.config = config or bundle.config
        self.miner = TemplateMiner(bundle.config.parsing, state=bundle.miner_state)
        trained = bundle.detector.threshold
        assert trained is not None, "a saved model is always calibrated"
        self.threshold = trained if threshold is None else threshold
        self.median = bundle.detector.median_ if bundle.detector.median_ is not None else trained
        ids = bundle.features.template_ids
        self._mean = {t: float(bundle.feature_mean[i]) for i, t in enumerate(ids)}
        self._std = {t: float(bundle.feature_std[i]) for i, t in enumerate(ids)}
        self._col = {name: i for i, name in enumerate(bundle.features.columns)}
        self._baseline_error_ratio = float(bundle.feature_mean[self._col["error_ratio"]])
        self._failure = re.compile(self.config.risk.failure_pattern)
        self._is_failure: dict[int, bool] = {}
        self._history: deque[Window] = deque(maxlen=BURST_LOOKBACK)
        self._notable: deque[LogEvent] = deque(maxlen=RECENT_NOTABLE)
        self._run = 0
        # Sessions come in order of first appearance, not one after another in time, so
        # "anomalous windows in a row" would chain unrelated sessions: the signal stays 0.
        self._sessions = bundle.config.windows.mode == "session"
        windows = bundle.config.windows
        self._size = timedelta(seconds=windows.size_seconds)
        self._step = (
            self._size if windows.mode == "fixed" else timedelta(seconds=windows.step_seconds)
        )
        self._run_start: datetime | None = None  # start of the current anomalous run
        self._last_start: datetime | None = None  # start of the previous anomalous window

    def _run_length(self, window: Window, is_anomaly: bool) -> int:
        """Anomalous windows in a row ending here, in non-overlapping window lengths.

        Counted in time, not in emitted windows: one burst lies in size/step overlapping
        sliding windows, which must not count as a run of its own. A missing window (empty
        windows are not emitted) or a normal one ends the run.
        """
        start = window.start
        if not is_anomaly or self._sessions or start is None:
            self._run_start = self._last_start = None
            return 0
        if self._last_start is None or start - self._last_start > self._step:
            self._run_start = start
        self._last_start = start
        assert self._run_start is not None
        return 1 + int((start - self._run_start) / self._size)

    def report(self, window: Window) -> WindowReport:
        row = self.bundle.features.transform([*self._history, window])[-1]
        self._history.append(window)
        score = float(self.bundle.detector.score(row.reshape(1, -1))[0])
        is_anomaly = score > self.threshold
        self._run = self._run_length(window, is_anomaly)
        signals = WindowSignals(
            anomaly_score=score,
            threshold=self.threshold,
            score_median=self.median,
            error_ratio=float(row[self._col["error_ratio"]]),
            baseline_error_ratio=self._baseline_error_ratio,
            critical_events=window.critical,
            failure_events=self._failures(window),
            unseen_templates=int(row[self._col["unseen_templates"]]),
            consecutive_anomalies=self._run,
        )
        risk = score_risk(signals, self.config.risk)
        explanation = None
        if is_anomaly or risk.level is not RiskLevel.LOW:
            explanation = explain_window(
                window,
                templates=self._texts(),
                baseline_mean=self._mean,
                baseline_std=self._std,
                cooccur=self.bundle.cooccur,
                before=self._before(window),
                config=self.config.explain,
            )
        self._notable.extend(window.notable)
        return WindowReport(
            key=window.key,
            start=window.start,
            end=window.end,
            total=window.total,
            errors=window.errors,
            warnings=window.warnings,
            anomaly_score=score,
            is_anomaly=is_anomaly,
            risk=risk,
            explanation=explanation,
        )

    def _texts(self) -> dict[int, str]:
        return {tid: text for tid, (text, _) in self.miner.templates().items()}

    def _failures(self, window: Window) -> int:
        if any(tid not in self._is_failure for tid in window.counts):
            self._is_failure = {
                tid: bool(self._failure.search(text)) for tid, text in self._texts().items()
            }
        return sum(n for tid, n in window.counts.items() if self._is_failure.get(tid, False))

    def _before(self, window: Window) -> list[LogEvent]:
        """Warnings and errors from the ``related_minutes`` before the window (time windows
        only: sessions overlap in time, so "before" has no clear meaning for them)."""
        if window.start is None or self.bundle.config.windows.mode == "session":
            return []
        since = window.start - timedelta(minutes=self.config.explain.related_minutes)
        seen: set[int] = set()
        before = []
        for event in self._notable:
            ts = event.timestamp
            if ts is not None and since <= ts < window.start and event.line_no not in seen:
                seen.add(event.line_no)
                before.append(event)
        return before


def analyze(
    lines: Iterable[str],
    source: str,
    parser: LineParser,
    bundle: ModelBundle,
    config: Config | None = None,
    threshold: float | None = None,
) -> AnalysisResult:
    """Score every window of a log with a trained model."""
    analyzer = Analyzer(bundle, config, threshold)
    stats = ParseStats()
    events = mine_events(
        lines,
        parser,
        analyzer.miner,
        stats,
        source=source,
        max_continuation=bundle.config.parsing.multiline_max_lines,
    )
    reports = [analyzer.report(w) for w in make_windows(events, bundle.config.windows)]
    return AnalysisResult(
        source=source,
        format=parser.name,
        detector=bundle.detector.name,
        threshold=analyzer.threshold,
        windowing=describe_windows(bundle.config.windows),
        analyzed_at=datetime.now().replace(microsecond=0),
        parse=stats,
        windows=reports,
    )
