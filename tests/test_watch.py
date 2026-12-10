import queue
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from logpulse import watch
from logpulse.parsing.reader import read_lines
from logpulse.schema import RiskLevel
from logpulse.watch import AlertGate, follow

POLL = 0.02
TIMEOUT = 5.0  # only ever waited out when something is broken


@contextmanager
def following(
    path: Path, *, from_start: bool = False, poll_seconds: float = POLL
) -> Iterator[queue.Queue[str]]:
    """Run follow() in a background thread; its lines arrive on the queue. Always stops it."""
    stop = threading.Event()
    lines: queue.Queue[str] = queue.Queue()
    errors: list[Exception] = []
    # Called here, not in the thread: the start position is fixed before the test writes.
    it = follow(path, poll_seconds=poll_seconds, from_start=from_start, stop=stop)

    def consume() -> None:
        try:
            for line in it:
                lines.put(line)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=consume, daemon=True)
    thread.start()
    try:
        yield lines
    finally:
        stop.set()
        thread.join(TIMEOUT)
        if errors:
            raise errors[0]  # the real failure, not the queue.Empty it caused
    assert not thread.is_alive(), "follow() ignored stop"


def take(lines: queue.Queue[str], n: int) -> list[str]:
    return [lines.get(timeout=TIMEOUT) for _ in range(n)]


def append(path: Path, data: bytes) -> None:
    with path.open("ab") as stream:
        stream.write(data)


def test_appended_lines_are_yielded_but_existing_ones_are_not(tmp_path: Path) -> None:
    path = tmp_path / "app.log"
    path.write_bytes(b"old 1\nold 2\n")
    with following(path) as lines:
        append(path, b"new 1\n")
        append(path, b"new 2\r\nnew 3\n")
        assert take(lines, 3) == ["new 1", "new 2", "new 3"]


def test_partial_line_waits_for_its_newline(tmp_path: Path) -> None:
    path = tmp_path / "app.log"
    path.write_bytes(b"")
    with following(path) as lines:
        append(path, b"first\nsec")
        assert take(lines, 1) == ["first"]
        with pytest.raises(queue.Empty):  # several polls pass without "sec" coming out
            lines.get(timeout=POLL * 5)
        append(path, b"ond\n")
        assert take(lines, 1) == ["second"]


def test_from_start_yields_existing_lines_decoded_like_read_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(watch, "READ_CHUNK", 4)  # lines and characters split across reads
    path = tmp_path / "app.log"
    path.write_bytes(b"\xef\xbb\xbfbom\r\n" + "café ü\n\n".encode() + b"bad \xff byte\nlast\n")
    expected = ["bom", "café ü", "", "bad � byte", "last"]
    with following(path, from_start=True) as lines:
        assert take(lines, 5) == expected == list(read_lines(path))


def test_truncation_in_place_restarts_from_the_beginning(tmp_path: Path) -> None:
    path = tmp_path / "app.log"
    path.write_bytes(b"")
    with following(path) as lines:
        append(path, b"one\ntwo\nthree\n")
        assert take(lines, 3) == ["one", "two", "three"]
        path.write_bytes(b"new\n")  # copytruncate: same file, now shorter than the read position
        assert take(lines, 1) == ["new"]


def test_rotation_by_rename_is_followed_into_the_new_file(tmp_path: Path) -> None:
    path = tmp_path / "app.log"
    path.write_bytes(b"")
    with following(path) as lines:
        append(path, b"old\nunfinished")
        assert take(lines, 1) == ["old"]  # read and closed, so Windows allows the rename
        path.rename(tmp_path / "app.log.1")
        # The new file appears whole and longer than the read position, so only the
        # st_dev/st_ino check can notice it is a different file.
        new = tmp_path / "app.log.new"
        new.write_bytes(b"first line of the new file\n")
        new.rename(path)
        assert take(lines, 2) == ["unfinished", "first line of the new file"]


def test_lines_the_rotated_file_got_after_the_last_poll_are_not_lost(tmp_path: Path) -> None:
    path = tmp_path / "app.log"
    path.write_bytes(b"")
    with following(path, poll_seconds=0.5) as lines:  # the rotation lands within one poll
        append(path, b"before\n")
        assert take(lines, 1) == ["before"]
        append(path, b"late one\nlate two\n")  # unseen: follow() is waiting out its poll
        path.rename(tmp_path / "app.log.1")
        path.write_bytes(b"new\n")
        assert take(lines, 3) == ["late one", "late two", "new"]


def test_truncation_regrown_past_the_read_position_within_one_poll(tmp_path: Path) -> None:
    path = tmp_path / "app.log"
    path.write_bytes(b"")
    with following(path, poll_seconds=0.5) as lines:
        append(path, b"short\n")
        assert take(lines, 1) == ["short"]
        path.write_bytes(b"a longer first line\n")  # same file, longer: only its head differs
        assert take(lines, 1) == ["a longer first line"]


def test_missing_file_is_waited_for_and_read_from_its_start(tmp_path: Path) -> None:
    path = tmp_path / "app.log"
    with following(path) as lines:
        time.sleep(POLL * 5)  # a few polls find nothing
        path.write_bytes(b"first\nsecond\n")
        assert take(lines, 2) == ["first", "second"]


def test_stop_ends_the_generator_promptly(tmp_path: Path) -> None:
    # The poll outlasts TIMEOUT, so following() only exits cleanly if stop cuts the wait short.
    with following(tmp_path / "app.log", poll_seconds=60):
        time.sleep(POLL * 5)  # let it settle into its wait


def test_alert_gate_suppresses_repeats_during_the_cooldown() -> None:
    now = 0.0
    gate = AlertGate(60, clock=lambda: now)
    assert gate.allow("app", RiskLevel.HIGH)
    now = 30.0
    assert not gate.allow("app", RiskLevel.HIGH)
    now = 59.9
    assert not gate.allow("app", RiskLevel.MODERATE)
    now = 60.0  # counted from the last allowed alert; suppressed ones do not extend it
    assert gate.allow("app", RiskLevel.HIGH)
    now = 61.0
    assert not gate.allow("app", RiskLevel.HIGH)


def test_alert_gate_lets_escalations_through_and_restarts_the_cooldown() -> None:
    now = 0.0
    gate = AlertGate(60, clock=lambda: now)
    assert gate.allow("app", RiskLevel.MODERATE)
    now = 10.0
    assert gate.allow("app", RiskLevel.HIGH)
    assert not gate.allow("app", RiskLevel.HIGH)
    assert not gate.allow("app", RiskLevel.MODERATE)
    now = 65.0  # past the first alert's cooldown, but the escalation restarted it
    assert not gate.allow("app", RiskLevel.HIGH)
    assert gate.allow("app", RiskLevel.CRITICAL)
    now = 125.0
    assert gate.allow("app", RiskLevel.LOW)  # cooldown over: any level passes


def test_alert_gate_keys_are_independent() -> None:
    gate = AlertGate(60, clock=lambda: 0.0)
    assert gate.allow("db", RiskLevel.HIGH)
    assert gate.allow("api", RiskLevel.HIGH)
    assert not gate.allow("db", RiskLevel.HIGH)
    assert gate.allow("api", RiskLevel.CRITICAL)
    assert not gate.allow("db", RiskLevel.HIGH)  # api's escalation does not reopen db


def test_alert_gate_forgets_keys_whose_cooldown_is_over() -> None:
    now = 0.0
    gate = AlertGate(60, clock=lambda: now)
    for n in range(10_000):  # never-repeating keys, one a second: HDFS block ids
        now = float(n)
        assert gate.allow(f"blk_{n}", RiskLevel.HIGH)
        assert not gate.allow(f"blk_{n}", RiskLevel.HIGH)
    assert len(gate._last) <= 2 * watch.PRUNE_FLOOR  # bounded, not 10,000
    assert not gate.allow("blk_9990", RiskLevel.HIGH)  # still cooling down after pruning
