"""Streaming: file -> lines -> events, with multiline grouping and malformed-line accounting.

Nothing here reads a whole file into memory, and no input line can raise.
"""

from __future__ import annotations

import re
from collections.abc import Generator, Iterable, Iterator
from pathlib import Path
from typing import IO

from logpulse.config import ParsingConfig
from logpulse.parsing.formats import Fields, LineParser, detect_format, get_parser
from logpulse.schema import LogEvent, MalformedLine, ParseStats

MAX_MALFORMED_EXAMPLES = 5
MAX_EXAMPLE_CHARS = 300
# C0/C1 control characters (tab and newline excepted) and lone surrogates: log text must not
# be able to drive the terminal (ESC sequences) or crash an encoder when printed.
_UNSAFE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]")


def clean(text: str) -> str:
    return text if text.isprintable() else _UNSAFE.sub("�", text)


def decode_lines(stream: IO[bytes]) -> Iterator[str]:
    """Text lines from a binary stream.

    Undecodable bytes become U+FFFD instead of raising, a UTF-8 BOM is dropped, and both
    LF and CRLF endings are stripped.
    """
    for raw in stream:
        yield raw.decode("utf-8-sig", errors="replace").rstrip("\r\n")


def read_lines(path: Path) -> Generator[str, None, None]:
    with path.open("rb") as stream:
        yield from decode_lines(stream)


def resolve_parser(path: Path, fmt: str, config: ParsingConfig) -> tuple[LineParser, float | None]:
    """Parser for ``fmt``. "auto" detects it from the head of the file and also returns the
    share of sampled lines it parsed; a named format returns ``None`` there."""
    if fmt != "auto":
        return get_parser(fmt, config), None
    lines = read_lines(path)
    try:
        return detect_format(lines, config)
    finally:
        lines.close()


def iter_events(
    lines: Iterable[str],
    parser: LineParser,
    stats: ParseStats,
    *,
    source: str,
    max_continuation: int = 200,
) -> Iterator[LogEvent]:
    """Group lines into events, updating ``stats`` as they stream past.

    A line the parser accepts starts a new event. In multiline formats a line it rejects
    belongs to the event before it (stack traces); everywhere else, and before the first
    event, it is malformed: skipped, counted, and the first few kept as examples.
    """
    start: tuple[int, str, Fields] | None = None
    continuation: list[str] = []
    for line_no, line in enumerate(lines, start=1):
        stats.lines += 1
        if not line.strip():
            stats.blank += 1
            continue
        fields = parser.parse(line)
        if fields is not None:
            if start is not None:
                stats.events += 1
                yield _event(source, *start, continuation)
            start, continuation = (line_no, line, fields), []
        elif parser.multiline and start is not None:
            if len(continuation) < max_continuation:
                continuation.append(line)
                stats.continuation += 1
            else:
                stats.truncated += 1
        else:
            stats.malformed += 1
            if len(stats.malformed_examples) < MAX_MALFORMED_EXAMPLES:
                example = MalformedLine(line_no=line_no, text=clean(line[:MAX_EXAMPLE_CHARS]))
                stats.malformed_examples.append(example)
    if start is not None:
        stats.events += 1
        yield _event(source, *start, continuation)


def _event(
    source: str, line_no: int, line: str, fields: Fields, continuation: list[str]
) -> LogEvent:
    tail = "\n" + "\n".join(continuation) if continuation else ""
    return LogEvent(
        timestamp=fields.timestamp,
        source=source,
        level=fields.level,
        message=clean(fields.message + tail),
        host=None if fields.host is None else clean(fields.host),
        process=None if fields.process is None else clean(fields.process),
        raw=clean(line + tail),
        line_no=line_no,
        extra=fields.extra,
    )
