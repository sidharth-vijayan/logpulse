"""Explanations for unusual windows: which templates deviate and what happened around them.

Everything reported here is a *potential contributing factor*, never a root cause: these
are events and templates that coincide with an unusual window, and coincidence is all
LogPulse can see.
"""

from __future__ import annotations

import heapq
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import Literal

import numpy as np

from logpulse.config import ExplainConfig
from logpulse.schema import Explanation, Level, LogEvent, RelatedEvent, TemplateDeviation
from logpulse.windows import Window

MIN_EXPECTED = 0.5  # a template at least this common in training is reported when missing
MIN_JACCARD = 0.5  # partners share at least half of the windows either of them appears in
MAX_CO_OCCURRING = 5
MAX_MESSAGE_CHARS = 300
MAX_MATCH_CHARS = 2000  # recommendation rules see this much of a line: bounds any regex
_SEVERITY = {Level.WARN: 1, Level.ERROR: 2, Level.CRITICAL: 3}


def cooccurrence(
    windows: Iterable[Window], *, top: int = 200, max_windows: int = 5000, per_template: int = 3
) -> dict[int, list[int]]:
    """Template id -> up to ``per_template`` templates that usually share a window with it.

    Only the ``top`` most frequent templates take part, over at most ``max_windows`` windows
    spread evenly through the input, so the cost stays flat however long the training log.
    Partners are ranked by Jaccard similarity (windows holding both / windows holding
    either) and must reach ``MIN_JACCARD``, so that "usually" holds: an ever-present template
    or a one-off coincidence is not a partner. Lift was the alternative, but it sits near 1
    for templates present in almost every window (most of a normal HDFS block), so it cannot
    rank their partners, and it peaks for two rare templates that met once.
    """
    items = list(windows)
    if len(items) > max_windows:
        items = [items[i * len(items) // max_windows] for i in range(max_windows)]
    totals: Counter[int] = Counter()
    for window in items:
        totals.update(window.counts)
    ids = [template_id for template_id, _ in totals.most_common(top)]
    column = {template_id: i for i, template_id in enumerate(ids)}
    presence = np.zeros((len(items), len(ids)))
    for row, window in enumerate(items):
        presence[row, [column[t] for t in window.counts if t in column]] = 1.0
    together = presence.T @ presence  # windows holding both templates
    alone = np.diag(together)  # windows holding each template: >= 1 for every id
    jaccard = together / (alone[:, None] + alone[None, :] - together)
    np.fill_diagonal(jaccard, 0.0)
    best = np.argsort(-jaccard, axis=1, kind="stable")[:, :per_template]
    return {
        template_id: [ids[j] for j in best[i] if jaccard[i, j] >= MIN_JACCARD]
        for i, template_id in enumerate(ids)
    }


def explain_window(
    window: Window,
    *,
    templates: dict[int, str],
    baseline_mean: dict[int, float],
    baseline_std: dict[int, float],
    cooccur: dict[int, list[int]],
    before: Sequence[LogEvent],
    config: ExplainConfig,
) -> Explanation:
    """Why ``window`` looks unusual, judged against per-template training baselines.

    ``before`` may hold any recent events: only warnings or worse from the
    ``config.related_minutes`` before the window's start are used, so a window without a
    start time gets no "before" events.
    """
    top = _top_templates(window, templates, baseline_mean, baseline_std, config.top_templates)
    top_ids = {d.template_id for d in top}
    partners = dict.fromkeys(
        p for d in top for p in cooccur.get(d.template_id, ()) if p not in top_ids
    )
    # A missing template describes something that did not happen: it must not trigger advice.
    texts = [e.message.partition("\n")[0][:MAX_MATCH_CHARS] for e in window.notable]
    texts += [d.template for d in top if d.count]
    advice = dict.fromkeys(
        rule.advice
        for rule in config.recommendations
        if any(re.search(rule.pattern, text) for text in texts)
    )
    return Explanation(
        top_templates=top,
        related_events=_related_events(window, before, config),
        co_occurring=[_text(templates, p) for p in list(partners)[:MAX_CO_OCCURRING]],
        services=dict(Counter(_service(e) or "unknown" for e in window.notable).most_common()),
        recommendations=list(advice)[: config.max_recommendations],
    )


def _top_templates(
    window: Window,
    templates: dict[int, str],
    mean: dict[int, float],
    std: dict[int, float],
    limit: int,
) -> list[TemplateDeviation]:
    """Templates furthest from their training mean, in standard deviations floored at 1.

    A common template that is missing counts too: a step that never happened (an HDFS
    block without its usual "terminating" line) can matter as much as an extra one.
    Templates exactly at their mean are not deviations and are left out.
    """
    missing = [t for t, m in mean.items() if m >= MIN_EXPECTED and t not in window.counts]
    scores = {
        t: abs(window.counts[t] - mean.get(t, 0.0)) / max(std.get(t, 1.0), 1.0)
        for t in [*window.counts, *missing]
    }
    ranked = heapq.nlargest(limit, (t for t in scores if scores[t] > 0), key=scores.__getitem__)
    return [
        TemplateDeviation(
            template_id=t,
            template=_text(templates, t),
            count=window.counts[t],
            expected=mean.get(t, 0.0),
            unseen=t not in mean,
        )
        for t in ranked
    ]


def _related_events(
    window: Window, before: Sequence[LogEvent], config: ExplainConfig
) -> list[RelatedEvent]:
    """Events during the window first, then before it; within each, most severe and recent."""
    limit = config.max_related_events
    during = _distinct(window.notable, "during", limit)
    earlier: list[RelatedEvent] = []
    start = window.start
    if start is not None:
        since = start - timedelta(minutes=config.related_minutes)
        candidates = [
            e
            for e in before
            if e.level in _SEVERITY and e.timestamp is not None and since <= e.timestamp < start
        ]
        earlier = _distinct(candidates, "before", limit - len(during))
    return during + earlier


def _distinct(
    events: Sequence[LogEvent], when: Literal["before", "during"], limit: int
) -> list[RelatedEvent]:
    """Highest-priority events first; identical messages collapse into one with a count."""
    kept: dict[tuple[Level, str | None, str], RelatedEvent] = {}
    for event in sorted(events, key=_priority, reverse=True):
        related = _related(event, when)
        key = (related.level, related.service, related.message)
        if key in kept:
            kept[key].repeats += 1
        elif len(kept) < limit:
            kept[key] = related
    return list(kept.values())


def _priority(event: LogEvent) -> tuple[int, datetime, int]:
    return _SEVERITY.get(event.level, 0), event.timestamp or datetime.min, event.line_no


def _related(event: LogEvent, when: Literal["before", "during"]) -> RelatedEvent:
    return RelatedEvent(
        timestamp=event.timestamp,
        level=event.level,
        service=_service(event),
        message=event.message.partition("\n")[0][:MAX_MESSAGE_CHARS],
        line_no=event.line_no,
        when=when,
    )


def _service(event: LogEvent) -> str | None:
    return event.process or event.host or None


def _text(templates: dict[int, str], template_id: int) -> str:
    return templates.get(template_id, f"template {template_id}")
