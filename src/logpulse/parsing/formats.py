"""Line formats (one line in, structured fields out) and format auto-detection.

Built-in formats are plain data (``FormatSpec``: a regex with named groups), the same
mechanism users get for custom formats in config.yaml. JSON Lines is the one special case.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from functools import lru_cache
from itertools import islice
from typing import Any, NamedTuple, Protocol

from logpulse.config import FormatSpec, ParsingConfig
from logpulse.schema import Level


class FormatDetectionError(ValueError):
    """No known format parses enough of the sampled lines."""


class Fields(NamedTuple):
    """What a format extracts from the first line of a record."""

    timestamp: datetime | None
    level: Level
    message: str
    host: str | None
    process: str | None
    extra: dict[str, str]


class LineParser(Protocol):
    name: str
    multiline: bool

    def parse(self, line: str) -> Fields | None:
        """Fields of a line that starts a record, or None if this format doesn't match it."""
        ...


# Listed in detection order: when two formats parse the same share of lines, the earlier wins.
BUILTIN_FORMATS: tuple[FormatSpec, ...] = (
    # 081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_...
    FormatSpec(
        name="hdfs",
        pattern=r"^(?P<timestamp>\d{6} \d{6}) (?P<pid>\d+) (?P<level>[A-Z]+) "
        r"(?P<process>[\w$.]+): (?P<message>.*)$",
        timestamp_format="%y%m%d %H%M%S",
    ),
    # - 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11
    #   RAS KERNEL INFO instruction cache parity error corrected
    # The first field is LogHub's ground-truth label ("-" = normal). It is kept in
    # extra["label"] for evaluation only and must never be used as a feature.
    # ~300 lines ("Kill job ... timed out") omit the repeated node field, hence optional.
    FormatSpec(
        name="bgl",
        pattern=r"^(?P<label>\S+) (?P<timestamp>\d+) (?P<date>\d{4}\.\d{2}\.\d{2}) (?P<host>\S+) "
        r"(?P<time>\S+) (?:(?P<node_repeat>\S+) )?(?P<type>RAS|NULL) (?P<process>\S+) "
        r"(?P<level>[A-Z]+)(?: (?P<message>.*))?$",
        timestamp_format="epoch",
    ),
    # 2026/11/30 10:00:00 [error] 812#812: *41 connect() failed (111: Connection refused) ...
    FormatSpec(
        name="nginx_error",
        pattern=r"^(?P<timestamp>\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}) \[(?P<level>[a-z]+)\] "
        r"(?P<pid>\d+)#(?P<tid>\d+): (?:\*(?P<cid>\d+) )?(?P<message>.*)$",
        timestamp_format="%Y/%m/%d %H:%M:%S",
    ),
    # 10.0.0.1 - - [30/Nov/2026:10:00:00 +0530] "GET /api/users/42 HTTP/1.1" 503 120 "-" "curl/8"
    # No level field: it is derived from the HTTP status (5xx ERROR, 4xx WARN).
    FormatSpec(
        name="nginx_access",
        pattern=r"^(?P<client>\S+) \S+ (?P<user>\S+) \[(?P<timestamp>[^\]]+)\] "
        r'"(?P<message>[^"]*)" (?P<status>\d{3}) (?P<bytes>\d+|-)'
        r'(?: "(?P<referer>[^"]*)" "(?P<agent>[^"]*)")?',
        timestamp_format="%d/%b/%Y:%H:%M:%S %z",
    ),
    # 2026-11-30 10:00:00,123 - app.db - ERROR - query failed      (+ traceback lines)
    # The logging-cookbook format: %(asctime)s - %(name)s - %(levelname)s - %(message)s
    FormatSpec(
        name="python",
        pattern=r"^(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) - (?P<process>\S+) - "
        r"(?P<level>[A-Z]+) - (?P<message>.*)$",
        multiline=True,
    ),
    # 2026-11-30T10:00:00.123456+05:30 web01 nginx[812]: worker process 813 exited
    FormatSpec(
        name="syslog_iso",
        pattern=r"^(?P<timestamp>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?"
        r"(?:Z|[+-]\d{2}:\d{2})?) (?P<host>\S+) (?P<process>[^\s\[:]+)(?:\[(?P<pid>\d+)\])?: "
        r"(?P<message>.*)$",
    ),
    # Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure; logname= uid=0
    # No level field: it is guessed from keywords (see normalize_level).
    FormatSpec(
        name="syslog",
        pattern=r"^(?P<timestamp>[A-Z][a-z]{2} [ \d]\d \d{2}:\d{2}:\d{2}) (?P<host>\S+) "
        r"(?P<process>[^\s\[:]+)(?:\[(?P<pid>\d+)\])?: (?P<message>.*)$",
        timestamp_format="%b %d %H:%M:%S",
    ),
)

# --- timestamps -------------------------------------------------------------------------

TimestampParser = Callable[[str], datetime]


def make_timestamp_parser(fmt: str, default_year: int | None = None) -> TimestampParser:
    """``str -> datetime`` for ``fmt``: "iso", "epoch" or a strptime format.

    Results are naive. Timestamps with a UTC offset are converted to UTC first, so naive and
    aware values never get compared (Python raises on that).
    """
    if fmt == "iso":
        return _from_iso
    if fmt == "epoch":
        return _from_epoch
    if "%Y" in fmt or "%y" in fmt:
        return lambda text: _strptime(text, fmt)
    # ponytail: year-less formats (BSD syslog) get one fixed year, so a log spanning New Year
    # goes backwards in time. Upgrade: roll the year over when the month decreases.
    year = default_year or datetime.now().year
    return lambda text: _strptime(f"{year} {text}", f"%Y {fmt}")


def _naive_utc(value: datetime) -> datetime:
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value


def _from_iso(text: str) -> datetime:
    return _naive_utc(datetime.fromisoformat(text))


def _from_epoch(text: str) -> datetime:
    seconds = float(text)
    if seconds > 1e11:  # milliseconds
        seconds /= 1000
    return datetime.fromtimestamp(seconds, UTC).replace(tzinfo=None)


@lru_cache(maxsize=4096)
def _strptime(text: str, fmt: str) -> datetime:
    # strptime is slow and neighbouring log lines usually repeat the same second.
    return _naive_utc(datetime.strptime(text, fmt))


# --- levels ---------------------------------------------------------------------------

# Numbers are pino / bunyan levels (10 trace ... 60 fatal); "INFORMATION" is .NET.
_LEVEL_NAMES: dict[str, Level] = {
    **dict.fromkeys(("TRACE", "DEBUG", "FINE", "FINER", "FINEST", "10", "20"), Level.DEBUG),
    **dict.fromkeys(("INFO", "INFORMATION", "NOTICE", "30"), Level.INFO),
    **dict.fromkeys(("WARN", "WARNING", "40"), Level.WARN),
    **dict.fromkeys(("ERROR", "ERR", "SEVERE", "50"), Level.ERROR),
    **dict.fromkeys(
        ("CRITICAL", "CRIT", "FATAL", "FAILURE", "ALERT", "EMERG", "PANIC", "60"), Level.CRITICAL
    ),
}
_LEVEL_KEYWORDS = (
    (re.compile(r"\b(?:fatal|panic|critical)\b", re.IGNORECASE), Level.CRITICAL),
    (re.compile(r"\b(?:error|exception|fail(?:ed|ure)?)\b", re.IGNORECASE), Level.ERROR),
    (re.compile(r"\bwarn(?:ing)?\b", re.IGNORECASE), Level.WARN),
)


def normalize_level(raw: str | None, status: str | None, message: str) -> Level:
    """Map a format's level text onto ``Level``.

    Without a recognised level, fall back to the HTTP status (access logs) or, failing that,
    a coarse keyword guess on the message; no keyword means UNKNOWN, not INFO.
    """
    if raw and raw.upper() in _LEVEL_NAMES:
        return _LEVEL_NAMES[raw.upper()]
    # isdecimal, not isdigit: "²" is a digit that int() rejects, and one bad line must
    # never crash the parser.
    if status and len(status) == 3 and status.isdecimal():
        code = int(status)
        return Level.ERROR if code >= 500 else Level.WARN if code >= 400 else Level.INFO
    for pattern, level in _LEVEL_KEYWORDS:
        if pattern.search(message):
            return level
    return Level.UNKNOWN


# --- parsers --------------------------------------------------------------------------

_EVENT_GROUPS = frozenset({"timestamp", "level", "message", "host", "process"})


class RegexParser:
    """A ``FormatSpec`` turned into a parser."""

    def __init__(self, spec: FormatSpec, default_year: int | None = None) -> None:
        self.name = spec.name
        self.multiline = spec.multiline
        self._match = re.compile(spec.pattern).match
        self._timestamp = make_timestamp_parser(spec.timestamp_format, default_year)

    def parse(self, line: str) -> Fields | None:
        found = self._match(line)
        if found is None:
            return None
        groups = found.groupdict()
        raw_time = groups.get("timestamp")
        try:
            timestamp = self._timestamp(raw_time) if raw_time else None
        except (ValueError, OverflowError, OSError):  # right shape, impossible value (month 13)
            return None
        message = groups["message"] or ""
        extra = {k: v for k, v in groups.items() if k not in _EVENT_GROUPS and v is not None}
        return Fields(
            timestamp=timestamp,
            level=normalize_level(groups.get("level"), extra.get("status"), message),
            message=message,
            host=groups.get("host"),
            process=groups.get("process"),
            extra=extra,
        )


# JSON Lines: the first key present in each tuple fills the field; other keys go to extra.
_JSON_KEYS: dict[str, tuple[str, ...]] = {
    "timestamp": ("timestamp", "@timestamp", "time", "ts", "datetime", "asctime"),
    "level": ("level", "levelname", "severity", "log.level", "lvl"),
    "message": ("message", "msg", "event", "log"),
    "host": ("host", "hostname"),
    "process": ("service", "logger", "name", "process", "component", "app"),
}


class JsonParser:
    """One JSON object per line; common key names are mapped onto event fields."""

    name = "json"
    multiline = False

    def parse(self, line: str) -> Fields | None:
        if not line.lstrip().startswith("{"):
            return None
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):  # invalid or absurdly nested
            return None
        if not isinstance(obj, dict):
            return None
        found = {field: _pop_first(obj, keys) for field, keys in _JSON_KEYS.items()}
        if found["message"] is None:
            return None
        try:
            timestamp = _json_timestamp(found["timestamp"])
        except (ValueError, OverflowError, OSError):
            return None
        message = _text(found["message"])
        extra = {key: _text(value) for key, value in obj.items()}
        return Fields(
            timestamp=timestamp,
            level=normalize_level(_optional_text(found["level"]), extra.get("status"), message),
            message=message,
            host=_optional_text(found["host"]),
            process=_optional_text(found["process"]),
            extra=extra,
        )


def _pop_first(obj: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in obj:
            return obj.pop(key)
    return None


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _optional_text(value: Any) -> str | None:
    return None if value is None else _text(value)


def _json_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"not a timestamp: {value!r}")
    if isinstance(value, int | float):
        return _from_epoch(str(value))
    text = str(value)
    return _from_epoch(text) if text.replace(".", "", 1).isdigit() else _from_iso(text)


# --- registry and detection -------------------------------------------------------------


def all_parsers(config: ParsingConfig) -> list[LineParser]:
    """Custom formats first (they win detection ties), then the built-ins they don't replace."""
    custom = {spec.name for spec in config.custom_formats}
    specs = [
        *config.custom_formats,
        *(spec for spec in BUILTIN_FORMATS if spec.name not in custom),
    ]
    parsers: list[LineParser] = [RegexParser(spec, config.default_year) for spec in specs]
    if "json" not in custom:
        parsers.append(JsonParser())
    return parsers


def get_parser(name: str, config: ParsingConfig) -> LineParser:
    parsers = all_parsers(config)
    for parser in parsers:
        if parser.name == name:
            return parser
    known = ", ".join(dict.fromkeys(p.name for p in parsers))
    raise ValueError(f"unknown format {name!r} (known: {known})")


def detect_format(lines: Iterable[str], config: ParsingConfig) -> tuple[LineParser, float]:
    """Pick the format that parses the largest share of the first non-blank lines.

    Returns the parser and that share. Continuation lines (stack traces) count against
    multiline formats here, which is why the default threshold is a lenient 50%.
    """
    sample = list(islice((line for line in lines if line.strip()), config.detect_sample_lines))
    if not sample:
        raise FormatDetectionError("nothing to detect a format from: no non-blank lines")
    best: LineParser | None = None
    best_rate = 0.0
    for parser in all_parsers(config):
        rate = sum(parser.parse(line) is not None for line in sample) / len(sample)
        if rate > best_rate:
            best, best_rate = parser, rate
    if best is None or best_rate < config.detect_min_match:
        closest = f"closest: {best.name} at {best_rate:.0%}" if best else "nothing matched"
        raise FormatDetectionError(
            f"no known format matches at least {config.detect_min_match:.0%} of the first "
            f"{len(sample)} lines ({closest}); pass --format or add a custom_formats entry "
            "to your config"
        )
    return best, best_rate
