from datetime import UTC, datetime

import pytest

from logpulse.config import FormatSpec, ParsingConfig
from logpulse.parsing.formats import (
    Fields,
    FormatDetectionError,
    all_parsers,
    detect_format,
    get_parser,
    normalize_level,
)
from logpulse.schema import Level

CONFIG = ParsingConfig(default_year=2005)

# format -> (example line, expected fields)
CASES = {
    "hdfs": (
        "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating",
        Fields(
            datetime(2008, 11, 9, 20, 36, 15),
            Level.INFO,
            "PacketResponder 1 for block blk_38865049064139660 terminating",
            None,
            "dfs.DataNode$PacketResponder",
            {"pid": "148"},
        ),
    ),
    "bgl": (
        "KERNDTLB 1118536327 2005.06.11 R30-M0-N9-C:J16-U01 2005-06-11-17.32.07.581048 R30-M0-N9-C:J16-U01 RAS KERNEL FATAL data TLB error interrupt",
        Fields(
            datetime(2005, 6, 12, 0, 32, 7),  # epoch field, i.e. UTC (the local time is PDT)
            Level.CRITICAL,
            "data TLB error interrupt",
            "R30-M0-N9-C:J16-U01",
            "KERNEL",
            {
                "label": "KERNDTLB",
                "date": "2005.06.11",
                "time": "2005-06-11-17.32.07.581048",
                "node_repeat": "R30-M0-N9-C:J16-U01",
                "type": "RAS",
            },
        ),
    ),
    "nginx_error": (
        "2026/11/30 10:00:00 [crit] 812#812: *41 connect() failed (111: Connection refused) while connecting to upstream",
        Fields(
            datetime(2026, 11, 30, 10, 0),
            Level.CRITICAL,
            "connect() failed (111: Connection refused) while connecting to upstream",
            None,
            None,
            {"pid": "812", "tid": "812", "cid": "41"},
        ),
    ),
    "nginx_access": (
        '10.0.0.1 - - [30/Nov/2026:10:00:00 +0530] "GET /api/users/42 HTTP/1.1" 503 120 "-" "curl/8.0"',
        Fields(
            datetime(2026, 11, 30, 4, 30),  # +05:30 converted to UTC
            Level.ERROR,  # from the 503 status
            "GET /api/users/42 HTTP/1.1",
            None,
            None,
            {
                "client": "10.0.0.1",
                "user": "-",
                "status": "503",
                "bytes": "120",
                "referer": "-",
                "agent": "curl/8.0",
            },
        ),
    ),
    "python": (
        "2026-11-30 10:00:00,123 - app.db - WARNING - pool exhausted, waiting",
        Fields(
            datetime(2026, 11, 30, 10, 0, 0, 123000),
            Level.WARN,
            "pool exhausted, waiting",
            None,
            "app.db",
            {},
        ),
    ),
    "syslog_iso": (
        "2026-11-30T10:00:00.123456+05:30 web01 nginx[812]: worker process 813 exited with code 0",
        Fields(
            datetime(2026, 11, 30, 4, 30, 0, 123456),
            Level.UNKNOWN,  # no level field and no keyword
            "worker process 813 exited with code 0",
            "web01",
            "nginx",
            {"pid": "812"},
        ),
    ),
    "syslog": (
        "Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure; logname= uid=0 rhost=218.188.2.4",
        Fields(
            datetime(2005, 6, 14, 15, 16, 1),  # year from parsing.default_year
            Level.ERROR,  # keyword guess: "failure"
            "authentication failure; logname= uid=0 rhost=218.188.2.4",
            "combo",
            "sshd(pam_unix)",
            {"pid": "19939"},
        ),
    ),
    "json": (
        '{"timestamp": "2026-11-30T10:00:00Z", "level": "warning", "message": "disk 91% full", "service": "api", "host": "web01", "request_id": "abc", "latency_ms": 12}',
        Fields(
            datetime(2026, 11, 30, 10, 0),
            Level.WARN,
            "disk 91% full",
            "web01",
            "api",
            {"request_id": "abc", "latency_ms": "12"},
        ),
    ),
}


@pytest.mark.parametrize("fmt", CASES)
def test_builtin_format_parses_its_example(fmt: str) -> None:
    line, expected = CASES[fmt]
    assert get_parser(fmt, CONFIG).parse(line) == expected


@pytest.mark.parametrize("fmt", CASES)
def test_detection_picks_the_right_format(fmt: str) -> None:
    line, _ = CASES[fmt]
    parser, rate = detect_format([line, "", line, "noise that matches nothing"], CONFIG)
    assert parser.name == fmt
    assert rate == pytest.approx(2 / 3)  # the blank line is not sampled


def test_other_formats_and_impossible_dates_are_rejected() -> None:
    hdfs = get_parser("hdfs", CONFIG)
    assert hdfs.parse(CASES["bgl"][0]) is None
    assert hdfs.parse("081399 203615 148 INFO dfs.X: month 13 does not exist") is None


def test_bgl_line_without_message() -> None:
    fields = get_parser("bgl", CONFIG).parse(
        "- 1117838570 2005.06.03 NULL 2005-06-03-15.42.50.675872 NULL RAS KERNEL INFO"
    )
    assert fields is not None
    assert fields.message == ""


def test_bgl_line_without_repeated_node_field() -> None:
    # ~300 real BGL lines look like this; they used to be skipped as malformed.
    line = "- 1119415930 2005.06.21 - 2005-06-21-21.52.10.214285 RAS KERNEL FATAL Kill job 20251 timed out. Block freed."
    fields = get_parser("bgl", CONFIG).parse(line)
    assert fields is not None
    assert (fields.level, fields.process) == (Level.CRITICAL, "KERNEL")
    assert fields.message == "Kill job 20251 timed out. Block freed."
    assert "node_repeat" not in fields.extra
    garbled = "- 1133447861 2005.12.01 - 2005-12-01-06.37.41.417709 time for a single instance of a correctable ddr. RAS KERNEL INFO 0 calls"
    assert get_parser("bgl", CONFIG).parse(garbled) is None


def test_json_edge_cases() -> None:
    parser = get_parser("json", CONFIG)
    for line in ("not json", "{broken", '{"no_message": 1}', "[1, 2]", "{" * 100_000):
        assert parser.parse(line) is None
    assert parser.parse('{"msg": "x", "time": true}') is None  # unusable timestamp
    epoch_ms = int(datetime(2026, 11, 30, 10, tzinfo=UTC).timestamp() * 1000)
    fields = parser.parse(f'{{"ts": {epoch_ms}, "msg": "x", "status": 404, "tags": ["a"]}}')
    assert fields is not None
    assert fields.timestamp == datetime(2026, 11, 30, 10, 0)
    assert fields.level is Level.WARN  # from the HTTP status
    assert fields.extra == {"status": "404", "tags": '["a"]'}


@pytest.mark.parametrize(
    ("raw", "status", "message", "expected"),
    [
        ("warning", None, "", Level.WARN),
        ("SEVERE", None, "", Level.ERROR),
        ("FAILURE", None, "", Level.CRITICAL),
        ("chatty", None, "", Level.UNKNOWN),
        ("Information", None, "", Level.INFO),
        ("50", None, "", Level.ERROR),  # pino numeric levels
        ("chatty", None, "Failed password for root", Level.ERROR),  # unknown -> keywords
        (None, "\u00b2", "", Level.UNKNOWN),  # "²".isdigit() but int("²") raises
        (None, "200", "", Level.INFO),
        (None, "404", "", Level.WARN),
        (None, None, "Kernel panic - not syncing", Level.CRITICAL),
        (None, None, "Failed password for root", Level.ERROR),
        (None, None, "all good", Level.UNKNOWN),
    ],
)
def test_normalize_level(
    raw: str | None, status: str | None, message: str, expected: Level
) -> None:
    assert normalize_level(raw, status, message) is expected


def test_detection_fails_loudly_on_unknown_text() -> None:
    with pytest.raises(FormatDetectionError, match="pass --format"):
        detect_format(["hello world", "just some prose"], CONFIG)
    with pytest.raises(FormatDetectionError, match="no non-blank lines"):
        detect_format(["", "   "], CONFIG)


def test_unknown_format_name() -> None:
    with pytest.raises(ValueError, match="unknown format 'nope'"):
        get_parser("nope", CONFIG)


def test_custom_format_is_detected_and_can_shadow_a_builtin() -> None:
    custom = FormatSpec(
        name="myapp",
        pattern=r"^(?P<timestamp>\S+ \S+) \[(?P<level>\w+)\] (?P<message>.*)$",
        timestamp_format="%Y-%m-%d %H:%M:%S",
        multiline=True,
    )
    parser, _ = detect_format(
        ["2026-11-30 10:00:00 [ERROR] boom"], ParsingConfig(custom_formats=[custom])
    )
    assert (parser.name, parser.multiline) == ("myapp", True)
    fields = parser.parse("2026-11-30 10:00:00 [ERROR] boom")
    assert fields is not None
    assert fields.level is Level.ERROR

    shadow = ParsingConfig(custom_formats=[custom.model_copy(update={"name": "hdfs"})])
    assert get_parser("hdfs", shadow).parse(CASES["hdfs"][0]) is None
    assert [p.name for p in all_parsers(shadow)].count("hdfs") == 1
    with pytest.raises(FormatDetectionError):  # the shadowed built-in can't win detection
        detect_format([CASES["hdfs"][0]], shadow)
