"""Data shapes shared across LogPulse."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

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
