"""Group events into the units that get scored: time windows (fixed or sliding) or sessions.

Both work on a stream (events in, finished windows out), so batch analysis and live watching
can share this code. Empty time windows are skipped rather than emitted.
"""

from __future__ import annotations

import re
from collections import Counter, deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from logpulse.config import WindowConfig
from logpulse.schema import Level, LogEvent

EPOCH = datetime(1970, 1, 1)
NOTABLE_LIMIT = 20  # warning-or-worse events kept per window for explanations
MAX_LATE_SECONDS = 3600  # later than this (or than a window) behind = clock jump: restart
_ERROR_LEVELS = frozenset({Level.ERROR, Level.CRITICAL})
_SEVERITY = {Level.WARN: 0, Level.ERROR: 1, Level.CRITICAL: 2}  # the notable levels


@dataclass(slots=True)
class Window:
    """Counts for one scoring unit."""

    key: str  # session id, or the window's start time
    start: datetime | None = None
    end: datetime | None = None
    counts: Counter[int] = field(default_factory=Counter)  # template id -> events
    total: int = 0
    errors: int = 0  # ERROR and CRITICAL
    warnings: int = 0
    critical: int = 0
    labelled: int = 0  # events carrying a ground-truth anomaly label (BGL): evaluation only
    # Up to NOTABLE_LIMIT WARN+ events, the most severe first: a flood of warnings must not
    # hide the CRITICAL event that came after it.
    notable: list[LogEvent] = field(default_factory=list)
    services: Counter[str] = field(default_factory=Counter)  # WARN+ events per service, all

    def add(self, event: LogEvent) -> None:
        self.total += 1
        if event.template_id is not None:
            self.counts[event.template_id] += 1
        if event.level in _ERROR_LEVELS:
            self.errors += 1
            if event.level is Level.CRITICAL:
                self.critical += 1
        elif event.level is Level.WARN:
            self.warnings += 1
        if event.level in _SEVERITY:
            self.services[event.process or event.host or "unknown"] += 1
            self._keep(event)
        if event.extra.get("label", "-") != "-":
            self.labelled += 1

    def absorb(self, other: Window) -> None:
        self.counts.update(other.counts)
        self.total += other.total
        self.errors += other.errors
        self.warnings += other.warnings
        self.critical += other.critical
        self.labelled += other.labelled
        self.services.update(other.services)
        for event in other.notable:
            self._keep(event)

    def _keep(self, event: LogEvent) -> None:
        if len(self.notable) < NOTABLE_LIMIT:
            self.notable.append(event)
            return
        weakest = min(range(NOTABLE_LIMIT), key=lambda i: _SEVERITY[self.notable[i].level])
        if _SEVERITY[event.level] > _SEVERITY[self.notable[weakest].level]:
            self.notable[weakest] = event


def make_windows(events: Iterable[LogEvent], config: WindowConfig) -> Iterator[Window]:
    if config.mode == "session":
        return session_windows(events, config.session_key, config.session_idle_seconds)
    step = config.size_seconds if config.mode == "fixed" else config.step_seconds
    return time_windows(events, config.size_seconds, step)


def time_windows(events: Iterable[LogEvent], size: int, step: int) -> Iterator[Window]:
    """Windows ``size`` seconds long, one starting every ``step`` seconds (fixed when equal).

    Events are bucketed by step; a window is the sum of ``size // step`` consecutive buckets
    and is emitted as soon as no later event can fall into it. Steps are aligned to the Unix
    epoch, so windows line up across files. Events should arrive in time order: a late
    event is counted in the current step, unless it is so late (``MAX_LATE_SECONDS`` or a
    whole window) that the clock must have jumped; then the open windows are emitted and
    windowing restarts from the new time. An event without a timestamp joins the current
    step (or is dropped if nothing timestamped has been seen yet).
    """
    span = size // step
    step_delta = timedelta(seconds=step)
    # An event this many steps behind is a clock jump, not a late line: one bad future-dated
    # timestamp would otherwise swallow every later event into its own step.
    max_late = max(span, MAX_LATE_SECONDS // step)
    buckets: deque[tuple[int, Window]] = deque()  # recent non-empty steps, oldest first
    current: int | None = None
    for event in events:
        if event.timestamp is not None:
            index = (event.timestamp - EPOCH) // step_delta
            if current is None:
                current = index
            elif index > current:
                yield from _finished(buckets, current, index, span, step, size)
                current = index
            elif current - index >= max_late:  # restart the windows from the new time
                yield from _finished(buckets, current, current + span, span, step, size)
                current = index
        if current is None:
            continue
        if not buckets or buckets[-1][0] != current:
            buckets.append((current, Window(key="")))
        buckets[-1][1].add(event)
    if current is not None:
        yield from _finished(buckets, current, current + span, span, step, size)


def _finished(
    buckets: deque[tuple[int, Window]], current: int, upcoming: int, span: int, step: int, size: int
) -> Iterator[Window]:
    """Emit windows whose last step is in [current, upcoming): no event can reach them now."""
    for last in range(current, min(upcoming, current + span)):  # later ones would be empty
        first = last - span + 1
        start = EPOCH + timedelta(seconds=first * step)
        window = Window(
            key=start.isoformat(sep=" "), start=start, end=start + timedelta(seconds=size)
        )
        for index, bucket in buckets:
            if first <= index <= last:
                window.absorb(bucket)
        if window.total:
            yield window
    while buckets and buckets[0][0] <= upcoming - span:  # too old for any future window
        buckets.popleft()


def session_windows(
    events: Iterable[LogEvent], key_pattern: str, idle_seconds: int | None = None
) -> Iterator[Window]:
    """One window per session id matched by ``key_pattern``; a line naming two ids joins both.

    Sessions have no natural end in a static file, so by default they are emitted when the
    input ends, in order of first appearance, and all of them stay in memory until then.
    With ``idle_seconds``, a session closes once the log's clock (its latest timestamp) is
    more than that past the session's last line, which bounds memory and lets ``watch`` score
    sessions live. A session that resumes after closing comes out as a second window with
    the same key.
    """
    pattern = re.compile(key_pattern)
    sessions: dict[str, Window] = {}
    idle = None if idle_seconds is None else timedelta(seconds=idle_seconds)
    clock: datetime | None = None  # the latest timestamp seen
    last_seen: dict[str, datetime | None] = {}  # idle mode: least recently active first
    for event in events:
        if event.timestamp is not None and (clock is None or event.timestamp > clock):
            clock = event.timestamp
        # dict, not set: drops repeats but keeps line order, so new sessions open in order
        for key in dict.fromkeys(m.group(0) for m in pattern.finditer(event.message)):
            window = sessions.get(key)
            if window is None:
                window = sessions[key] = Window(key=key)
            window.add(event)
            if event.timestamp is not None:
                if window.start is None or event.timestamp < window.start:
                    window.start = event.timestamp
                if window.end is None or event.timestamp > window.end:
                    window.end = event.timestamp
            if idle is not None:
                last_seen.pop(key, None)
                last_seen[key] = clock
        if idle is None or clock is None:
            continue
        while last_seen:
            key, seen = next(iter(last_seen.items()))
            if seen is None:  # active before the first timestamp: count from now
                last_seen[key] = clock
                break
            if clock - seen <= idle:
                break
            del last_seen[key]
            yield sessions.pop(key)
    yield from sessions.values()
