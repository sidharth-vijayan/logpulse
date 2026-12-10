import time

from logpulse.config import ParsingConfig
from logpulse.parsing.templates import TemplateMiner
from logpulse.schema import Level, LogEvent

CONFIG = ParsingConfig()
RECEIVING = [
    "Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
    "Receiving block blk_7503483334202473044 src: /10.251.215.16:55695 dest: /10.251.215.16:50010",
]


def event(message: str) -> LogEvent:
    return LogEvent(
        timestamp=None, source="t", level=Level.INFO, message=message, raw=message, line_no=1
    )


def test_masked_variables_share_one_template() -> None:
    miner = TemplateMiner(CONFIG)
    first, second = (miner.add(event(m)) for m in RECEIVING)
    assert first.template_id == second.template_id
    assert second.template == "Receiving block <BLK> src: /<IP> dest: /<IP>"


def test_different_statements_get_different_templates() -> None:
    miner = TemplateMiner(CONFIG)
    a = miner.add(event(RECEIVING[0]))
    b = miner.add(event("PacketResponder 1 for block blk_38865049064139660 terminating"))
    assert a.template_id != b.template_id
    assert b.template == "PacketResponder <NUM> for block <BLK> terminating"
    assert len(miner.templates()) == 2


def test_params_are_extracted_on_request() -> None:
    miner = TemplateMiner(CONFIG)
    assert miner.add(event(RECEIVING[0])).params == []
    annotated = miner.add(event(RECEIVING[1]), with_params=True)
    assert annotated.params == [
        "blk_7503483334202473044",
        "10.251.215.16:55695",
        "10.251.215.16:50010",
    ]


def test_only_the_first_line_shapes_the_template() -> None:
    miner = TemplateMiner(CONFIG)
    plain = miner.add(event("query failed"))
    traced = miner.add(event("query failed\nTraceback (most recent call last):\nTimeoutError: x"))
    assert plain.template_id == traced.template_id


def test_state_round_trip_keeps_ids_and_keeps_learning() -> None:
    miner = TemplateMiner(CONFIG)
    original = miner.add(event(RECEIVING[0]))
    restored = TemplateMiner(CONFIG, state=miner.state())
    assert restored.templates() == miner.templates()
    assert restored.add(event(RECEIVING[1])).template_id == original.template_id
    new = restored.add(event("Verification succeeded for blk_123"))
    assert new.template_id not in miner.templates()


def test_numbers_and_ips_ending_a_sentence_are_masked() -> None:
    miner = TemplateMiner(CONFIG)
    assert miner.add(event("request took 5.")).template == "request took <NUM>."
    assert miner.add(event("lost peer 10.0.0.1. retrying")).template == "lost peer <IP>. retrying"
    assert miner.add(event("version 1.2.3 loaded")).template == "version 1.2.3 loaded"


def test_trailing_whitespace_keeps_parameter_extraction_fast() -> None:
    # Drain3's ^...$ parameter regex used to backtrack exponentially on trailing whitespace.
    miner = TemplateMiner(CONFIG)

    def message(tag: str) -> str:
        return " ".join(f"c{i} {tag}{i}" for i in range(14)) + " end"

    miner.add(event(message("x")))
    miner.add(event(message("y")))
    started = time.perf_counter()
    parsed = miner.add(event(message("z") + "   "), with_params=True)
    assert time.perf_counter() - started < 1
    assert parsed.params == [f"z{i}" for i in range(14)]


def test_max_clusters_evicts_the_least_recently_used_template() -> None:
    # Drain3's bounded cluster store subclasses cachetools.LRUCache; this guards it against
    # the newer cachetools that MLflow pulls in (drain3 pins 4.2.1).
    miner = TemplateMiner(ParsingConfig.model_validate({"drain": {"max_clusters": 2}}))
    words = ("alpha", "bravo", "charlie")
    ids = [miner.add(event(f"{w} started fine")).template_id for w in words[:2]]
    miner.add(event("alpha started fine"))  # alpha is now the most recently used
    miner.add(event("charlie went away quietly"))  # a third template: bravo is evicted
    assert sorted(t for t, _ in miner.templates().values()) == [
        "alpha started fine",
        "charlie went away quietly",
    ]
    assert ids[0] in miner.templates()
