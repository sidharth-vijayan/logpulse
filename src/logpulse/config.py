"""Typed configuration, loaded from YAML.

Defaults live here in code. ``config.yaml`` at the repo root documents every key with the
same values, and a test keeps the two identical.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)


class ConfigError(ValueError):
    """The config file is missing, unreadable or invalid."""


class _Strict(BaseModel):
    # Unknown keys are errors: a typo in config.yaml fails loudly instead of being ignored.
    model_config = ConfigDict(extra="forbid")


def _compile(pattern: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error as e:
        raise ValueError(f"invalid regex {pattern!r}: {e}") from e


class MaskRule(_Strict):
    """Text matching ``pattern`` is replaced by ``<mask>`` before template mining."""

    mask: str
    pattern: str

    @field_validator("pattern")
    @classmethod
    def _valid_regex(cls, pattern: str) -> str:
        _compile(pattern)
        return pattern


class FormatSpec(_Strict):
    """A line format: a regex with named groups.

    Groups ``timestamp``, ``level``, ``host``, ``process`` and ``message`` fill event fields
    (only ``message`` is required); any other named group is kept in ``LogEvent.extra``.
    """

    name: str
    pattern: str
    timestamp_format: str = "iso"  # "iso", "epoch" (seconds or ms) or a strptime format
    multiline: bool = False  # lines that don't match continue the previous event

    @field_validator("pattern")
    @classmethod
    def _needs_message_group(cls, pattern: str) -> str:
        if "message" not in _compile(pattern).groupindex:
            raise ValueError("pattern needs a named group (?P<message>...)")
        return pattern

    @field_validator("timestamp_format")
    @classmethod
    def _valid_timestamp_format(cls, fmt: str) -> str:
        # A bad directive would otherwise only surface as every timestamp silently missing.
        if fmt not in ("iso", "epoch"):
            # Year-less formats get a year prefixed when parsing (see make_timestamp_parser).
            full = fmt if "%Y" in fmt or "%y" in fmt else f"%Y {fmt}"
            sample = datetime(2001, 2, 3, 4, 5, 6, 7000, tzinfo=UTC)
            try:
                datetime.strptime(sample.strftime(full), full)
            except ValueError as e:
                raise ValueError(f"invalid timestamp_format {fmt!r}: {e}") from e
        return fmt


class DrainConfig(_Strict):
    """Drain3 template-miner settings (see docs/DECISIONS.md)."""

    sim_th: float = Field(0.4, gt=0, lt=1)
    depth: int = Field(4, ge=3)
    max_children: int = Field(100, ge=1)
    max_clusters: int | None = Field(None, ge=1)


# Order matters: rules run top to bottom, so specific shapes go before generic numbers.
DEFAULT_MASKING = (
    MaskRule(mask="BLK", pattern=r"blk_-?\d+"),
    MaskRule(mask="UUID", pattern=r"\b[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}\b"),
    MaskRule(mask="IP", pattern=r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?(?!\d|\.\d)"),
    MaskRule(mask="HEX", pattern=r"\b0[xX][0-9a-fA-F]+\b"),
    MaskRule(mask="PATH", pattern=r"(?<![\w/])(?:/[\w.\-]+){2,}/?"),
    MaskRule(mask="NUM", pattern=r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?!\w|\.\d)"),
)


class ParsingConfig(_Strict):
    detect_sample_lines: int = Field(200, ge=1)
    detect_min_match: float = Field(0.5, gt=0, le=1)
    multiline_max_lines: int = Field(200, ge=0)
    default_year: int | None = Field(None, ge=1000, le=9999)
    drain: DrainConfig = Field(default_factory=DrainConfig)
    masking: list[MaskRule] = Field(default_factory=lambda: list(DEFAULT_MASKING))
    custom_formats: list[FormatSpec] = Field(default_factory=list)


class WindowConfig(_Strict):
    """How events are grouped before scoring."""

    mode: Literal["fixed", "sliding", "session"] = "sliding"
    size_seconds: int = Field(300, ge=1)
    step_seconds: int = Field(60, ge=1)  # sliding only; fixed windows step by their size
    session_key: str = r"blk_-?\d+"  # session mode: each match names a session the line joins
    # session mode: close a session this long after its last line (None: when the input ends)
    session_idle_seconds: int | None = Field(None, ge=1)

    @field_validator("session_key")
    @classmethod
    def _valid_regex(cls, pattern: str) -> str:
        _compile(pattern)
        return pattern

    @model_validator(mode="after")
    def _step_divides_size(self) -> WindowConfig:
        if self.mode == "sliding" and self.size_seconds % self.step_seconds:
            raise ValueError("size_seconds must be a multiple of step_seconds")
        return self


class ModelConfig(_Strict):
    detector: Literal["zscore", "iforest", "pca"] = "pca"
    # Alarm threshold from out-of-fold scores of training windows: this quantile of them, i.e.
    # the share of normal windows allowed below it (0.99 -> ~1% false alarms on normal data)...
    threshold_quantile: float = Field(0.99, gt=0, lt=1)
    # ...or, when set, their median + this many median absolute deviations: more recall, less
    # precision (docs/detector-study.md); the quantile stays the fallback when the MAD is 0.
    threshold_mads: float | None = Field(None, gt=0)


class RiskWeights(_Strict):
    """Maximum points each signal can add to the 0-100 risk score (defaults sum to 100)."""

    anomaly_score: float = Field(35, ge=0)
    error_rate: float = Field(20, ge=0)
    critical_events: float = Field(15, ge=0)
    repeated_failures: float = Field(10, ge=0)
    unseen_templates: float = Field(10, ge=0)
    consecutive_anomalies: float = Field(10, ge=0)


class RiskLevels(_Strict):
    """Lowest score of each level; anything below ``moderate`` is LOW."""

    moderate: int = Field(30, ge=1, le=100)
    high: int = Field(60, ge=1, le=100)
    critical: int = Field(80, ge=1, le=100)

    @model_validator(mode="after")
    def _increasing(self) -> RiskLevels:
        if not self.moderate < self.high < self.critical:
            raise ValueError("levels must increase: moderate < high < critical")
        return self


class RiskConfig(_Strict):
    weights: RiskWeights = Field(default_factory=RiskWeights)
    levels: RiskLevels = Field(default_factory=RiskLevels)
    # The value at which a signal earns its full weight (it scales linearly up to there).
    error_rate_increase_full: float = Field(0.25, gt=0)  # error ratio above training baseline
    critical_events_full: int = Field(3, ge=1)
    repeated_failures_full: int = Field(10, ge=2)  # one failure scores 0; repeats add points
    unseen_templates_full: int = Field(3, ge=1)
    consecutive_anomalies_full: int = Field(3, ge=2)  # anomalous windows in a row
    # Templates matching this count as failures for the repeated_failures signal.
    failure_pattern: str = (
        r"(?i)\b(?:timed?[ -]?out|refused|unreachable|failed|failure|exception)\b"
    )

    @field_validator("failure_pattern")
    @classmethod
    def _valid_regex(cls, pattern: str) -> str:
        _compile(pattern)
        return pattern


class Recommendation(_Strict):
    """Advice shown when ``pattern`` matches a window's notable messages or top templates."""

    pattern: str
    advice: str

    @field_validator("pattern")
    @classmethod
    def _valid_regex(cls, pattern: str) -> str:
        _compile(pattern)
        return pattern


DEFAULT_RECOMMENDATIONS = (
    Recommendation(
        pattern=r"(?i)^(?=.*\b(?:db|database|sql|jdbc|postgres|mysql|pool)\b)(?=.*\btime(?:d[ -]?out|out)\b)",
        advice="Database timeouts: check database health, slow queries and the connection-pool size.",
    ),
    Recommendation(
        pattern=r"(?i)\b(?:connection refused|connection reset|unreachable|no route to host)\b",
        advice="Connections refused or reset: check that the downstream service is up and reachable (ports, firewall, DNS).",
    ),
    Recommendation(
        pattern=r"(?i)\b(?:out of memory|outofmemory\w*|memoryerror|oom[- ]?kill\w*)\b",
        advice="Memory exhaustion: check memory limits, recent load and possible leaks.",
    ),
    Recommendation(
        pattern=r"(?i)\b(?:no space left|disk full|quota exceeded)\b",
        advice="Disk space: free space or grow the volume before writes start failing.",
    ),
    Recommendation(
        pattern=r"(?i)\b(?:permission denied|access denied|unauthori[sz]ed|forbidden|authentication failure)\b",
        advice="Permission or authentication failures: check credentials, file permissions and recent config changes.",
    ),
    Recommendation(
        pattern=r"(?i)\btime(?:d[ -]?out|out)\b",
        advice="Timeouts: check the latency of the dependency being called and the timeout settings.",
    ),
    Recommendation(
        pattern=r"(?i)\b(?:parity|ecc|machine check|hardware)\b",
        advice="Hardware-level errors: check the health of the affected node.",
    ),
    Recommendation(
        pattern=r"(?i)\b(?:replica\w*|datanode|block)\b.*\b(?:exception|fail\w*|error)\b",
        advice="Storage or replication errors: check DataNode health and the network between nodes.",
    ),
)


class ExplainConfig(_Strict):
    top_templates: int = Field(5, ge=1)
    related_minutes: int = Field(10, ge=0)  # look-back for warnings/errors before a window
    max_related_events: int = Field(10, ge=0)
    max_recommendations: int = Field(3, ge=0)
    recommendations: list[Recommendation] = Field(
        default_factory=lambda: list(DEFAULT_RECOMMENDATIONS)
    )


class WatchConfig(_Strict):
    poll_seconds: float = Field(1.0, gt=0)
    cooldown_seconds: int = Field(300, ge=0)  # repeat alerts for the same thing are held back
    alert_level: Literal["MODERATE", "HIGH", "CRITICAL"] = "HIGH"


class Config(_Strict):
    parsing: ParsingConfig = Field(default_factory=ParsingConfig)
    windows: WindowConfig = Field(default_factory=WindowConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    explain: ExplainConfig = Field(default_factory=ExplainConfig)
    watch: WatchConfig = Field(default_factory=WatchConfig)


def load_config(path: Path | None = None) -> Config:
    """Validated config from a YAML file; ``None`` gives the built-in defaults."""
    if path is None:
        return Config()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise ConfigError(f"cannot read {path}: {e}") from e
    if data is None:  # empty file
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    try:
        return Config.model_validate(data)
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in e.errors()
        )
        raise ConfigError(f"{path}: {problems}") from e
