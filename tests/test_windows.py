import time
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timedelta

from logpulse.config import WindowConfig
from logpulse.schema import Level, LogEvent
from logpulse.windows import EPOCH, Window, make_windows, session_windows, time_windows

T0 = datetime(2024, 1, 1, 12, 0)  # on a minute boundary
BLK = r"blk_-?\d+"


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def event(
    seconds: float | None,
    level: Level = Level.INFO,
    *,
    template_id: int | None = 1,
    message: str = "m",
    label: str | None = None,
) -> LogEvent:
    return LogEvent(
        timestamp=None if seconds is None else at(seconds),
        source="test",
        level=level,
        message=message,
        template_id=template_id,
        raw=message,
        line_no=1,
        extra={} if label is None else {"label": label},
    )


def test_fixed_windows_start_on_epoch_aligned_steps_and_skip_empty_ones() -> None:
    windows = list(time_windows([event(5), event(50), event(130)], 60, 60))
    assert [(w.key, w.start, w.end, w.total) for w in windows] == [
        ("2024-01-01 12:00:00", at(0), at(60), 2),
        ("2024-01-01 12:02:00", at(120), at(180), 1),
    ]
    (odd,) = time_windows([event(5)], 7, 7)
    assert (odd.start - EPOCH) % timedelta(seconds=7) == timedelta(0)
    assert odd.start <= at(5) < odd.end


def test_window_counts_levels_templates_and_labels() -> None:
    events = [
        event(1, Level.INFO, template_id=1),
        event(2, Level.DEBUG, template_id=1, label="-"),
        event(3, Level.WARN, template_id=2),
        event(4, Level.ERROR, template_id=2, label="KERNDTLB"),
        event(5, Level.CRITICAL, template_id=3, label="KERNMNTF"),
        event(6, Level.UNKNOWN, template_id=None),
    ]
    (window,) = time_windows(events, 60, 60)
    assert window.counts == Counter({1: 2, 2: 2, 3: 1})
    assert (window.total, window.errors, window.warnings, window.critical) == (6, 2, 1, 1)
    assert window.labelled == 2
    assert window.notable == events[2:5]


def test_notable_keeps_only_the_first_20_warn_or_worse_events() -> None:
    events = [event(i, Level.WARN if i % 2 else Level.INFO) for i in range(50)]
    (window,) = time_windows(events, 60, 60)
    assert window.warnings == 25
    assert window.notable == [e for e in events if e.level is Level.WARN][:20]


def test_absorb_adds_counts_and_keeps_the_most_severe_notable_events() -> None:
    warnings = [event(i, Level.WARN, template_id=1) for i in range(15)]
    critical = [event(i, Level.CRITICAL, template_id=2, label="FATAL") for i in range(10)]
    first, second = Window(key="a"), Window(key="b")
    for e in warnings:
        first.add(e)
    for e in critical:
        second.add(e)
    first.absorb(second)
    assert first.counts == Counter({1: 15, 2: 10})
    assert (first.total, first.errors, first.warnings, first.critical) == (25, 10, 15, 10)
    assert first.labelled == 10
    # Capped at NOTABLE_LIMIT (20), and the later CRITICAL events push out warnings.
    assert len(first.notable) == 20
    kept = [e for e in first.notable if e.level is Level.CRITICAL]
    assert sorted(kept, key=lambda e: e.timestamp or 0) == critical
    assert first.services == Counter({"unknown": 25})


def test_sliding_windows_overlap() -> None:
    windows = list(time_windows([event(s) for s in (0, 30, 60, 90)], 60, 30))
    assert [w.total for w in windows] == [1, 2, 2, 2, 1]
    assert [w.start for w in windows] == [at(s) for s in (-30, 0, 30, 60, 90)]
    assert [w.end for w in windows] == [at(s) for s in (30, 60, 90, 120, 150)]


def test_late_and_untimed_events_join_the_current_step() -> None:
    # The leading untimed event has no step to join yet, so it is dropped.
    events = [event(None), event(0), event(60), event(10), event(None)]
    assert [w.total for w in time_windows(events, 60, 60)] == [1, 3]


def test_long_gap_does_not_walk_the_empty_steps() -> None:
    started = time.perf_counter()
    windows = list(time_windows([event(0), event(30 * 86400)], 1, 1))  # 2.6M empty steps between
    assert len(windows) == 2
    assert time.perf_counter() - started < 0.5


def test_session_windows_group_lines_by_block_id() -> None:
    events = [
        event(10, message="Receiving block blk_7"),
        event(5, message="Receiving block blk_-3"),
        event(20, message="Copying blk_7 to blk_9"),
        event(None, message="Verified blk_-3: blk_-3 is fine"),
        event(3, message="Late line for blk_7"),
        event(30, message="no block here"),
    ]
    windows = list(session_windows(events, BLK))
    assert [(w.key, w.total, w.start, w.end) for w in windows] == [
        ("blk_7", 3, at(3), at(20)),
        ("blk_-3", 2, at(5), at(5)),
        ("blk_9", 1, at(20), at(20)),
    ]


def test_sessions_first_named_on_one_line_keep_the_line_order() -> None:
    ids = [f"blk_{n}" for n in (5, -2, 9, 1, 7, 3, -8, 4)]
    windows = session_windows([event(0, message=" ".join(ids))], BLK)
    assert [w.key for w in windows] == ids


def test_idle_sessions_close_early_and_a_resumed_session_reopens() -> None:
    events = [
        event(0, message="blk_1 opened"),
        event(5, message="blk_2 opened"),
        event(50, message="blk_2 still busy"),
        event(70, message="blk_3 opened"),  # blk_1 idle 70 s > 60 s: closes here
        event(200, message="blk_1 is back"),  # blk_2 and blk_3 idle too long: close first
    ]
    out: list[tuple[str, int]] = []
    for window in session_windows(events, BLK, idle_seconds=60):
        out.append((window.key, window.total))
    assert out == [("blk_1", 1), ("blk_2", 2), ("blk_3", 1), ("blk_1", 1)]


def test_idle_sessions_are_emitted_while_the_input_is_still_running() -> None:
    def endless() -> Iterator[LogEvent]:
        for n in range(10**9):  # a live log: never ends
            yield event(n * 10, message=f"blk_{n}")

    first = next(session_windows(endless(), BLK, idle_seconds=30))
    assert first.key == "blk_0"


def test_make_windows_follows_the_configured_mode() -> None:
    events = [event(s, message=f"blk_{s}") for s in (0, 30, 60, 90)]
    fixed = WindowConfig(mode="fixed", size_seconds=60, step_seconds=30)  # step is ignored
    sliding = WindowConfig(mode="sliding", size_seconds=60, step_seconds=30)
    assert [w.total for w in make_windows(events, fixed)] == [2, 2]
    assert [w.total for w in make_windows(events, sliding)] == [1, 2, 2, 2, 1]
    sessions = make_windows(events, WindowConfig(mode="session"))
    assert [w.key for w in sessions] == ["blk_0", "blk_30", "blk_60", "blk_90"]


def test_a_bad_future_timestamp_does_not_swallow_later_events() -> None:
    # Without restarting, every later event would be "late" and pile into the 10-days-ahead step.
    events = [event(0), event(10 * 86400), event(60), event(120), event(180)]
    windows = list(time_windows(events, 60, 60))
    assert [w.total for w in windows] == [1, 1, 1, 1, 1]
    assert [w.start for w in windows] == [at(0), at(10 * 86400), at(60), at(120), at(180)]
