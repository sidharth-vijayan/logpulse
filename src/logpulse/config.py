"""Typed configuration, loaded from YAML.

Defaults live here in code. ``config.yaml`` at the repo root documents every key with the
same values, and a test keeps the two identical.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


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
    MaskRule(mask="IP", pattern=r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?(?![\d.])"),
    MaskRule(mask="HEX", pattern=r"\b0[xX][0-9a-fA-F]+\b"),
    MaskRule(mask="PATH", pattern=r"(?<![\w/])(?:/[\w.\-]+){2,}/?"),
    MaskRule(mask="NUM", pattern=r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.])"),
)


class ParsingConfig(_Strict):
    detect_sample_lines: int = Field(200, ge=1)
    detect_min_match: float = Field(0.5, gt=0, le=1)
    multiline_max_lines: int = Field(200, ge=0)
    default_year: int | None = Field(None, ge=1)
    drain: DrainConfig = Field(default_factory=DrainConfig)
    masking: list[MaskRule] = Field(default_factory=lambda: list(DEFAULT_MASKING))
    custom_formats: list[FormatSpec] = Field(default_factory=list)


class Config(_Strict):
    parsing: ParsingConfig = Field(default_factory=ParsingConfig)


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
