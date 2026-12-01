"""Live-file building blocks for ``logpulse watch``: follow a growing log, throttle its alerts.

The file is polled rather than watched through OS notifications (inotify, ReadDirectoryChangesW):
stdlib only, the same on every platform, works on network shares, and one stat per second is
cheap.
"""

from __future__ import annotations

import contextlib
import io
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from logpulse.parsing.reader import decode_lines
from logpulse.schema import RISK_ORDER, RiskLevel

READ_CHUNK = 1 << 20  # bytes per read: bounds memory and how long the file is held open


def follow(
    path: Path,
    *,
    poll_seconds: float = 1.0,
    from_start: bool = False,
    stop: threading.Event | None = None,
) -> Iterator[str]:
    """``tail -F``: yield each line appended to ``path``, decoded exactly like ``decode_lines``.

    Following starts at the end of the file as it is when this is called, not at the first
    ``next()``, so nothing written in between is skipped; ``from_start`` reads it all first.
    A partial last line is held back until its newline arrives. A missing file is waited for,
    then read from its start. When the file is rotated (renamed and recreated, so its
    ``st_dev``/``st_ino`` change) or truncated in place (its size drops below the read
    position), reading restarts at byte 0, and a held-back partial line is yielded as is,
    since its file has ended.

    The file is opened only to read and closed before anything is yielded: Windows refuses to
    rename a file that another process holds open, which would break the writer's rotation.
    Setting ``stop`` ends the generator before its next read without waiting out the poll.
    """
    identity: tuple[int, int] | None = None  # (st_dev, st_ino) of the file being read
    position = 0
    if not from_start:
        with contextlib.suppress(FileNotFoundError):
            info = path.stat()
            identity, position = (info.st_dev, info.st_ino), info.st_size
    return _follow(path, identity, position, poll_seconds, stop)


def _follow(
    path: Path,
    identity: tuple[int, int] | None,
    position: int,
    poll_seconds: float,
    stop: threading.Event | None,
) -> Iterator[str]:
    pending = b""  # bytes after the last newline
    while stop is None or not stop.is_set():
        data, replaced = b"", False
        # FileNotFoundError: not created yet, or between a rotation's rename and create.
        with contextlib.suppress(FileNotFoundError):
            info = path.stat()
            # ponytail: lines the old file got after the last poll are lost, and a truncation
            # regrown past the read position within one poll goes unseen; upgrades: drain the
            # renamed file, fingerprint the file's head (as Filebeat does).
            if (info.st_dev, info.st_ino) != identity or info.st_size < position:
                identity, position, replaced = (info.st_dev, info.st_ino), 0, True
            if info.st_size > position:
                with path.open("rb") as stream:
                    stream.seek(position)
                    data = stream.read(READ_CHUNK)
        if replaced and pending:
            yield from decode_lines(io.BytesIO(pending))
            pending = b""
        position += len(data)
        complete, newline, pending = (pending + data).rpartition(b"\n")
        yield from decode_lines(io.BytesIO(complete + newline))
        if len(data) < READ_CHUNK:  # caught up with the writer
            if stop is None:
                time.sleep(poll_seconds)
            else:
                stop.wait(poll_seconds)


class AlertGate:
    """Cooldown / dedup for live alerts.

    One incident usually spans several consecutive windows; without a cooldown ``watch`` would
    repeat the same alert for each of them. A key that alerted stays quiet for
    ``cooldown_seconds``, but an escalation to a higher level always gets through, because
    getting worse is news.
    """

    def __init__(
        self, cooldown_seconds: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._cooldown = cooldown_seconds
        self._clock = clock  # monotonic: wall-clock jumps (NTP, DST) must not reopen the gate
        # key -> (time, RISK_ORDER index) of its last allowed alert
        # ponytail: one entry per key forever; prune entries older than the cooldown if keys
        # are unbounded (e.g. HDFS block ids)
        self._last: dict[str, tuple[float, int]] = {}

    def allow(self, key: str, level: RiskLevel) -> bool:
        """Whether to emit this alert; an allowed alert restarts the key's cooldown."""
        now, rank = self._clock(), RISK_ORDER.index(level)
        last = self._last.get(key)
        if last is not None and now - last[0] < self._cooldown and rank <= last[1]:
            return False
        self._last[key] = (now, rank)
        return True
