from pathlib import Path

import pytest

from logpulse.config import ParsingConfig
from logpulse.parsing.formats import get_parser
from logpulse.parsing.reader import iter_events, read_lines, resolve_parser
from logpulse.schema import Level, LogEvent, ParseStats

CONFIG = ParsingConfig()
DATA = Path(__file__).parent / "data"

HDFS_LINE = "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010"
PYTHON_LOG = [
    "2026-11-30 10:00:00,000 - app - INFO - started",
    "2026-11-30 10:00:01,000 - app.db - ERROR - query failed",
    "Traceback (most recent call last):",
    '  File "db.py", line 12, in run',
    "TimeoutError: timed out after 30s",
    "",
    "2026-11-30 10:00:02,000 - app - INFO - recovered",
]


def parse(
    lines: list[str], fmt: str, max_continuation: int = 200
) -> tuple[list[LogEvent], ParseStats]:
    stats = ParseStats()
    parser = get_parser(fmt, CONFIG)
    events = iter_events(lines, parser, stats, source="t", max_continuation=max_continuation)
    return list(events), stats


def test_stack_trace_attaches_to_its_event() -> None:
    events, stats = parse(PYTHON_LOG, "python")
    assert [e.line_no for e in events] == [1, 2, 7]
    failed = events[1]
    assert failed.level is Level.ERROR
    assert failed.message.splitlines() == ["query failed", *PYTHON_LOG[2:5]]
    assert failed.raw.splitlines() == PYTHON_LOG[1:5]
    assert (stats.lines, stats.events, stats.continuation, stats.blank) == (7, 3, 3, 1)
    assert stats.malformed == 0


def test_continuation_lines_are_capped_and_counted() -> None:
    events, stats = parse(PYTHON_LOG, "python", max_continuation=1)
    assert events[1].message.count("\n") == 1
    assert (stats.continuation, stats.truncated) == (1, 2)


def test_text_before_the_first_record_is_malformed() -> None:
    events, stats = parse(["preamble", *PYTHON_LOG], "python")
    assert len(events) == 3
    assert stats.malformed == 1
    assert stats.malformed_examples[0].line_no == 1


def test_single_line_format_skips_and_counts_malformed_lines() -> None:
    lines = [HDFS_LINE, "not a log line", HDFS_LINE, *[f"junk {i}" for i in range(10)]]
    events, stats = parse(lines, "hdfs")
    assert [e.line_no for e in events] == [1, 3]
    assert stats.malformed == 11
    assert len(stats.malformed_examples) == 5  # only the first few are kept
    assert stats.malformed_examples[0].text == "not a log line"


def test_binary_garbage_never_raises(tmp_path: Path) -> None:
    path = tmp_path / "garbage.log"
    path.write_bytes(bytes(range(256)) * 64 + b"\n" + HDFS_LINE.encode() + b"\n\xff\xfe\x00")
    stats = ParseStats()
    events = list(iter_events(read_lines(path), get_parser("hdfs", CONFIG), stats, source="g"))
    assert len(events) == 1
    assert stats.malformed > 0


def test_bom_and_crlf_are_stripped(tmp_path: Path) -> None:
    path = tmp_path / "windows.log"
    path.write_bytes(b"\xef\xbb\xbf" + (HDFS_LINE.encode() + b"\r\n") * 2)
    assert list(read_lines(path)) == [HDFS_LINE, HDFS_LINE]


def test_resolve_parser_detects_or_uses_the_named_format(tmp_path: Path) -> None:
    path = tmp_path / "hdfs.log"
    path.write_text(HDFS_LINE + "\n", encoding="utf-8")
    parser, rate = resolve_parser(path, "auto", CONFIG)
    assert (parser.name, rate) == ("hdfs", 1.0)
    parser, rate = resolve_parser(path, "json", CONFIG)
    assert (parser.name, rate) == ("json", None)


@pytest.mark.parametrize(
    ("sample", "fmt"), [("hdfs_sample.log", "hdfs"), ("bgl_sample.log", "bgl")]
)
def test_loghub_samples_parse_cleanly(sample: str, fmt: str) -> None:
    path = DATA / sample
    parser, rate = resolve_parser(path, "auto", CONFIG)
    assert parser.name == fmt
    assert rate == 1.0
    stats = ParseStats()
    events = list(iter_events(read_lines(path), parser, stats, source=sample))
    assert stats.malformed == 0
    assert len(events) == stats.lines - stats.blank
    assert all(e.timestamp is not None for e in events)


def test_control_characters_and_surrogates_are_neutralised() -> None:
    (parsed,), _ = parse([HDFS_LINE + " \x1b[31mred\x1b[0m \ud800"], "hdfs")
    for text in (parsed.message, parsed.raw):
        assert "\x1b" not in text and "\ud800" not in text
        assert text.endswith(" \ufffd[31mred\ufffd[0m \ufffd")
    _, stats = parse(["\x1b]0;pwned\x07 not a record"], "hdfs")
    assert stats.malformed_examples[0].text == "\ufffd]0;pwned\ufffd not a record"
