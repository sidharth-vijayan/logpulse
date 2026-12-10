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
PRUNE_FLOOR = 1024  # alert keys kept before the first prune
HEAD_BYTES = 1024  # first bytes compared to spot a truncated file (Filebeat uses 1024 too)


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
    then read from its start.

    Rotation by rename (logrotate, Python's ``RotatingFileHandler``) is noticed when the path's
    ``st_dev``/``st_ino`` change. The renamed file is then looked up by that identity in the
    same directory and read to its end first, so lines written to it after the last poll are
    not lost; a file moved elsewhere, compressed or deleted before the poll can't be drained.
    Truncation in place (copytruncate) is noticed when the size drops below the read position,
    or when the file's first bytes no longer match what was read, which also catches a file
    truncated and regrown past the read position within one poll. Either way reading restarts
    at byte 0, and a held-back partial line is yielded as is, since its file has ended. Lines
    written between the last poll and a truncation are gone with it: copytruncate's own flaw.

    The file is opened only to read and closed before anything is yielded: Windows refuses to
    rename a file that another process holds open, which would break the writer's rotation.
    Setting ``stop`` ends the generator before its next read without waiting out the poll.
    """
    identity: tuple[int, int] | None = None  # (st_dev, st_ino) of the file being read
    position, head = 0, b""
    if not from_start:
        with contextlib.suppress(FileNotFoundError):
            info = path.stat()
            identity, position = (info.st_dev, info.st_ino), info.st_size
            head = _read(path, 0, min(position, HEAD_BYTES))
    return _follow(path, identity, position, head, poll_seconds, stop)


def _follow(
    path: Path,
    identity: tuple[int, int] | None,
    position: int,
    head: bytes,  # the file's first bytes up to HEAD_BYTES, as read: its fingerprint
    poll_seconds: float,
    stop: threading.Event | None,
) -> Iterator[str]:
    pending = b""  # bytes after the last newline
    while stop is None or not stop.is_set():
        data, ended = b"", None  # ended: the rest of a file that is finished, yielded whole
        # FileNotFoundError: not created yet, or between a rotation's rename and create.
        with contextlib.suppress(FileNotFoundError):
            info = path.stat()
            if (info.st_dev, info.st_ino) != identity:
                if identity is not None:  # rotated: finish the renamed file first
                    ended = pending + _rotated_rest(path, identity, position)
                identity, position, head, pending = (info.st_dev, info.st_ino), 0, b"", b""
            elif info.st_size < position or (
                info.st_size > position and _read(path, 0, len(head)) != head
            ):  # truncated in place
                ended, position, head, pending = pending, 0, b"", b""
            if info.st_size > position:
                data = _read(path, position, READ_CHUNK)
        if ended:
            yield from decode_lines(io.BytesIO(ended))
        if position < HEAD_BYTES:  # head is still the whole file up to position
            head = (head + data)[:HEAD_BYTES]
        position += len(data)
        complete, newline, pending = (pending + data).rpartition(b"\n")
        yield from decode_lines(io.BytesIO(complete + newline))
        if len(data) < READ_CHUNK:  # caught up with the writer
            if stop is None:
                time.sleep(poll_seconds)
            else:
                stop.wait(poll_seconds)


def _read(path: Path, start: int, size: int) -> bytes:
    with path.open("rb") as stream:
        stream.seek(start)
        return stream.read(size)


def _rotated_rest(path: Path, identity: tuple[int, int], position: int) -> bytes:
    """What the file renamed away from ``path`` got after ``position``; empty if it's gone."""
    for sibling in path.parent.iterdir():
        with contextlib.suppress(OSError):  # vanished or unreadable meanwhile
            info = sibling.stat()
            if (info.st_dev, info.st_ino) == identity and sibling != path:
                return _read(sibling, position, info.st_size - position)
    return b""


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
        self._last: dict[str, tuple[float, int]] = {}
        self._prune_at = PRUNE_FLOOR

    def allow(self, key: str, level: RiskLevel) -> bool:
        """Whether to emit this alert; an allowed alert restarts the key's cooldown."""
        now, rank = self._clock(), RISK_ORDER.index(level)
        last = self._last.get(key)
        if last is not None and now - last[0] < self._cooldown and rank <= last[1]:
            return False
        self._last[key] = (now, rank)
        if len(self._last) >= self._prune_at:
            self._prune(now)
        return True

    def _prune(self, now: float) -> None:
        """Forget keys whose cooldown is over: they would be let through anyway.

        Runs when the table doubles since the last prune, so it costs O(1) per alert and the
        table stays within twice the keys that alerted during one cooldown, even when keys
        never repeat (HDFS block ids).
        """
        self._last = {k: v for k, v in self._last.items() if now - v[0] < self._cooldown}
        self._prune_at = max(PRUNE_FLOOR, 2 * len(self._last))
