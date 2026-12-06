import time
from collections import Counter
from datetime import datetime, timedelta
from typing import Any

from logpulse.config import ExplainConfig, Recommendation
from logpulse.explain import MAX_MESSAGE_CHARS, cooccurrence, explain_window
from logpulse.schema import Explanation, Level, LogEvent
from logpulse.windows import Window

START = datetime(2026, 1, 1, 12, 0)
TEMPLATES = {
    1: "Receiving block <BLK> src: /<IP> dest: /<IP>",
    2: "PacketResponder <NUM> for block <BLK> terminating",
    3: "Verification succeeded for <BLK>",
    4: "Exception in receiveBlock for block <BLK>",
}
MEAN = {1: 3.0, 2: 3.0, 3: 0.2, 4: 0.01}
STD = {1: 0.5, 2: 0.5, 3: 0.4, 4: 0.1}


def event(
    message: str,
    level: Level = Level.ERROR,
    *,
    minute: float | None = 1,
    line_no: int = 1,
    process: str | None = None,
    host: str | None = None,
) -> LogEvent:
    timestamp = None if minute is None else START + timedelta(minutes=minute)
    return LogEvent(
        timestamp=timestamp,
        source="t",
        level=level,
        message=message,
        raw=message,
        line_no=line_no,
        process=process,
        host=host,
    )


def window(counts: dict[int, int], notable: list[LogEvent] | None = None) -> Window:
    end = START + timedelta(minutes=5)
    return Window(key="w", start=START, end=end, counts=Counter(counts), notable=notable or [])


def explain(win: Window, **overrides: Any) -> Explanation:
    args: dict[str, Any] = {
        "templates": TEMPLATES,
        "baseline_mean": MEAN,
        "baseline_std": STD,
        "cooccur": {},
        "before": [],
        "config": ExplainConfig(),
    }
    return explain_window(win, **(args | overrides))


def test_top_templates_rank_extra_unseen_and_missing_templates() -> None:
    # 1 sits at its mean; 2 (3 per training window) is missing; 3 is missing but was rare
    # anyway; 4 appears once more than usual; 9 was never seen in training.
    counts = {1: 3, 4: 1, 9: 2}
    top = explain(window(counts)).top_templates
    assert [(d.template_id, d.count, d.expected, d.unseen) for d in top] == [
        (2, 0, 3.0, False),  # 3 below its mean
        (9, 2, 0.0, True),  # 2 above an unseen template's mean of 0
        (4, 1, 0.01, False),  # 0.99 above: its std of 0.1 is floored at 1
    ]
    assert top[0].template == TEMPLATES[2]
    assert top[1].template == "template 9"
    limited = explain(window(counts), config=ExplainConfig(top_templates=2)).top_templates
    assert [d.template_id for d in limited] == [2, 9]


def test_related_events_prefer_during_then_severity_then_recency() -> None:
    during = [
        event("disk slow", Level.WARN, minute=1, line_no=10, host="node-1"),
        event("write failed", minute=2, line_no=20, process="dfs.DataNode", host="node-1"),
        event("kernel panic\n  at frame 1", Level.CRITICAL, minute=3, line_no=30),
        event("x" * 1000, minute=4, line_no=40),
    ]
    before = [
        event("retrying", Level.WARN, minute=-1, line_no=8),
        event("node lost", Level.CRITICAL, minute=-2, line_no=7),
        event("conn reset", minute=-3, line_no=5),
        event("chatty", Level.INFO, minute=-2, line_no=6),  # not a warning or worse
        event("old crash", Level.CRITICAL, minute=-30, line_no=1),  # outside related_minutes
        event("undated", minute=None, line_no=2),  # cannot be placed before the window
        event("at start", minute=0, line_no=9),  # inside the window, not before it
    ]
    related = explain(window({1: 3}, during), before=before).related_events
    assert [(r.when, r.line_no) for r in related] == [
        ("during", 30),
        ("during", 40),
        ("during", 20),
        ("during", 10),
        ("before", 7),
        ("before", 5),
        ("before", 8),
    ]
    assert related[0].message == "kernel panic"
    assert len(related[1].message) == MAX_MESSAGE_CHARS
    assert [r.service for r in related[:4]] == [None, None, "dfs.DataNode", "node-1"]

    config = ExplainConfig(max_related_events=5)
    limited = explain(window({1: 3}, during), before=before, config=config).related_events
    assert [(r.when, r.line_no) for r in limited] == [(r.when, r.line_no) for r in related[:5]]


def test_services_count_notable_events_by_process_then_host() -> None:
    notable = [
        event("a", host="h2"),
        event("b", process="api", host="h1"),
        event("c", process="api"),
        event("d"),
    ]
    win = window({1: 3})
    for e in notable:
        win.add(e)
    services = explain(win).services
    assert list(services.items()) == [("api", 2), ("h2", 1), ("unknown", 1)]


def test_co_occurring_lists_partners_of_top_templates_once() -> None:
    cooccur = {2: [1, 4, 3], 4: [2, 1, 5, 6, 7, 8]}
    result = explain(window({1: 3, 4: 1, 9: 2}), cooccur=cooccur)
    # Top templates are 2, 9 and 4: partners that are top templates (4, 2) or repeats (1)
    # are skipped, and at most five are kept.
    assert result.co_occurring == [
        TEMPLATES[1],
        TEMPLATES[3],
        "template 5",
        "template 6",
        "template 7",
    ]


def test_db_pool_timeout_gets_database_advice_first() -> None:
    notable = [event("DB connection pool timed out")]
    recommendations = explain(window({1: 3}, notable)).recommendations
    assert recommendations[0].startswith("Database timeouts")


def test_recommendations_are_deduplicated_limited_and_ignore_missing_templates() -> None:
    rules = [
        ("refused", "A"),
        ("(?i)connection", "A"),  # same advice: listed once
        ("terminating", "B"),  # only template 2 says this, and it is missing
        ("disk", "D"),  # only on the second line of the message
        ("(?i)exception", "C"),  # top template 4, present in the window
        ("refused", "E"),
    ]
    config = ExplainConfig(recommendations=[Recommendation(pattern=p, advice=a) for p, a in rules])
    win = window({1: 3, 4: 1}, [event("Connection refused\nCaused by: disk full")])
    assert explain(win, config=config).recommendations == ["A", "C", "E"]
    config = config.model_copy(update={"max_recommendations": 2})
    assert explain(win, config=config).recommendations == ["A", "C"]


def test_window_without_events_or_start_time() -> None:
    session = Window(key="blk_1", counts=Counter({1: 3}))  # no start, no notable events
    result = explain(session, before=[event("Connection refused", minute=-1)])
    assert [d.template_id for d in result.top_templates] == [2]
    assert (result.related_events, result.services, result.recommendations) == ([], {}, [])


def with_templates(*template_ids: int) -> Window:
    return Window(key="w", counts=Counter(template_ids))


def test_cooccurrence_ranks_partners_by_jaccard() -> None:
    # 1 is in every window, so sharing windows with it means little (Jaccard 0.4 or less),
    # although it shares as many windows with 2 as 3 does.
    windows = [with_templates(1, 2, 3, 4)] * 3 + [with_templates(1, 2, 3)] + [with_templates(1)] * 6
    assert cooccurrence(windows) == {1: [], 2: [3, 4], 3: [2, 4], 4: [2, 3]}
    assert cooccurrence(windows, per_template=1) == {1: [], 2: [3], 3: [2], 4: [2]}
    assert cooccurrence(windows, top=3) == {1: [], 2: [3], 3: [2]}  # 4 is the least frequent
    assert cooccurrence([]) == {}


def test_cooccurrence_samples_at_most_max_windows_evenly() -> None:
    windows = [with_templates(5, 6) if i % 2 == 0 else with_templates(7, 8) for i in range(10)]
    assert cooccurrence(windows) == {5: [6], 6: [5], 7: [8], 8: [7]}
    # 5 of 10 windows, evenly spaced, is every second one: 7 and 8 are never looked at.
    assert cooccurrence(iter(windows), max_windows=5) == {5: [6], 6: [5]}


def test_recommendation_rules_stay_fast_on_a_huge_line() -> None:
    notable = [event("x " * 25_000), event("block " * 10_000)]
    started = time.perf_counter()
    explain(window({1: 3}, notable))
    assert time.perf_counter() - started < 1


def test_identical_related_messages_collapse_into_one_with_a_count() -> None:
    during = [event("socket closed", Level.CRITICAL, line_no=n) for n in range(4)]
    during.append(event("socket closed", Level.ERROR, line_no=9))  # other level: kept apart
    related = explain(window({1: 3}, during)).related_events
    assert [(r.level, r.repeats) for r in related] == [(Level.CRITICAL, 4), (Level.ERROR, 1)]
