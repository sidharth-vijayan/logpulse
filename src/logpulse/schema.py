"""Data shapes shared across LogPulse."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Level(StrEnum):
    """Severity, normalised across formats (WARNING -> WARN, SEVERE -> ERROR, FATAL -> CRITICAL)."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"
    UNKNOWN = "UNKNOWN"


class LogEvent(BaseModel):
    """One log record: a line plus any continuation lines attached to it."""

    timestamp: datetime | None  # naive; converted to UTC when the source carried an offset
    source: str
    level: Level
    message: str  # text after the line header; continuation lines follow after "\n"
    template_id: int | None = None  # Drain3 cluster id
    template: str | None = None
    host: str | None = None
    process: str | None = None  # process, component or logger name
    params: list[str] = Field(default_factory=list)  # values behind the template's placeholders
    raw: str
    line_no: int  # line where the record starts, 1-based
    extra: dict[str, str] = Field(default_factory=dict)  # other named fields: pid, status, label


class MalformedLine(BaseModel):
    line_no: int
    text: str


class ParseStats(BaseModel):
    """Counters filled in while a file streams through the parser."""

    lines: int = 0
    events: int = 0
    blank: int = 0
    continuation: int = 0  # lines attached to the previous event (multiline formats)
    truncated: int = 0  # continuation lines dropped past parsing.multiline_max_lines
    malformed: int = 0  # lines that start no record: skipped
    malformed_examples: list[MalformedLine] = Field(default_factory=list)


# --- analysis results ---------------------------------------------------------------------


class RiskLevel(StrEnum):
    LOW = "LOW"  # 0-29 with default config
    MODERATE = "MODERATE"  # 30-59
    HIGH = "HIGH"  # 60-79
    CRITICAL = "CRITICAL"  # 80-100


RISK_ORDER = (RiskLevel.LOW, RiskLevel.MODERATE, RiskLevel.HIGH, RiskLevel.CRITICAL)


class SignalContribution(BaseModel):
    """How many of the 0-100 risk points one signal added, and why."""

    signal: str  # e.g. "anomaly_score"
    points: float
    max_points: float  # the signal's weight in config.yaml
    detail: str  # plain English, e.g. "error rate 42% vs 3% in training"


class RiskScore(BaseModel):
    score: int  # 0-100
    level: RiskLevel
    breakdown: list[SignalContribution]


class TemplateDeviation(BaseModel):
    template_id: int
    template: str
    count: int  # occurrences in this window
    expected: float  # mean occurrences per training window
    unseen: bool = False  # the training data never produced this template


class RelatedEvent(BaseModel):
    timestamp: datetime | None
    level: Level
    service: str | None  # process, or host when there is no process
    message: str  # first line only
    line_no: int
    when: Literal["before", "during"]  # relative to the window
    repeats: int = 1  # identical messages (same level and service) collapsed into this one


class Explanation(BaseModel):
    """Why a window looks unusual.

    Related events are *potential contributing factors*, never a root cause.
    """

    top_templates: list[TemplateDeviation]
    related_events: list[RelatedEvent]
    co_occurring: list[str]  # templates that usually appear alongside the top deviating ones
    services: dict[str, int]  # service -> warning/error/critical events during the window
    recommendations: list[str]


class WindowReport(BaseModel):
    key: str  # session id or window start
    start: datetime | None
    end: datetime | None
    total: int
    errors: int
    warnings: int
    anomaly_score: float
    is_anomaly: bool
    risk: RiskScore
    explanation: Explanation | None = None  # filled for anomalous or MODERATE-and-above windows


class AnalysisResult(BaseModel):
    source: str
    format: str
    detector: str
    threshold: float
    windowing: str  # human description, e.g. "sliding windows of 300 s every 60 s"
    analyzed_at: datetime
    parse: ParseStats
    windows: list[WindowReport]  # in time order

    def riskiest(self, n: int) -> list[WindowReport]:
        """The ``n`` highest-risk windows (ties: earliest first). Sliding windows overlap, so
        one that overlaps a window already picked is skipped: each entry is its own stretch
        of time rather than the same incident seen through neighbouring windows."""
        ranked = sorted(self.windows, key=lambda w: w.risk.score, reverse=True)
        if not self.windowing.startswith("sliding"):
            return ranked[:n]
        picked: list[WindowReport] = []
        for w in ranked:
            if len(picked) == n:
                break
            if not any(_overlap(w, p) for p in picked):
                picked.append(w)
        return picked


def _overlap(a: WindowReport, b: WindowReport) -> bool:
    if a.start is None or a.end is None or b.start is None or b.end is None:
        return False
    return a.start < b.end and b.start < a.end
