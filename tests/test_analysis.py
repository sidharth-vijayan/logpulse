from pathlib import Path

from conftest import T0, AppLog

from logpulse.analysis import analyze
from logpulse.config import Config, WindowConfig
from logpulse.parsing.formats import get_parser
from logpulse.parsing.reader import read_lines
from logpulse.parsing.templates import TemplateMiner
from logpulse.pipeline import ModelBundle, mine_events, train
from logpulse.schema import RISK_ORDER, ParseStats, RiskLevel
from logpulse.windows import make_windows

MINUTES = Config(windows=WindowConfig(mode="fixed", size_seconds=60))


def trained_model(tmp_path: Path, app_log: AppLog) -> ModelBundle:
    healthy = app_log(tmp_path / "healthy.log", minutes=120, seed=1)
    miner = TemplateMiner(MINUTES.parsing)
    events = mine_events(
        read_lines(healthy),
        get_parser("python", MINUTES.parsing),
        miner,
        ParseStats(),
        source=healthy.name,
        max_continuation=200,
    )
    return train(list(make_windows(events, MINUTES.windows)), miner, MINUTES, "python", "healthy")


def test_incident_windows_are_risky_and_explained(tmp_path: Path, app_log: AppLog) -> None:
    bundle = trained_model(tmp_path, app_log)
    log = app_log(tmp_path / "incident.log", minutes=60, seed=2, incident=range(30, 33))
    result = analyze(read_lines(log), log.name, get_parser("python", MINUTES.parsing), bundle)

    assert len(result.windows) == 60
    incident = [w for w in result.windows if w.start and 30 <= (w.start - T0).seconds // 60 < 33]
    assert len(incident) == 3
    assert all(w.is_anomaly for w in incident)
    assert all(RISK_ORDER.index(w.risk.level) >= RISK_ORDER.index(RiskLevel.HIGH) for w in incident)
    assert incident[-1].risk.level is RiskLevel.CRITICAL  # third anomalous window in a row

    peak = max(result.windows, key=lambda w: w.risk.score)
    assert peak in incident
    explanation = peak.explanation
    assert explanation is not None
    assert any(d.unseen and "timed out" in d.template for d in explanation.top_templates)
    assert any(a.startswith("Database timeouts") for a in explanation.recommendations)
    assert explanation.services.get("app.db", 0) > 0

    quiet = [w for w in result.windows if w not in incident]
    assert sum(w.risk.level is not RiskLevel.LOW for w in quiet) <= 2  # ~1% alarm rate by design


def test_breakdown_adds_up_to_the_score(tmp_path: Path, app_log: AppLog) -> None:
    bundle = trained_model(tmp_path, app_log)
    log = app_log(tmp_path / "incident.log", minutes=40, seed=3, incident=range(20, 22))
    result = analyze(read_lines(log), log.name, get_parser("python", MINUTES.parsing), bundle)
    for w in result.windows:
        assert abs(sum(c.points for c in w.risk.breakdown) - w.risk.score) <= 0.5 + 1e-9


def test_sessions_never_count_as_consecutive_anomalies() -> None:
    # Sessions arrive in order of first appearance, so neighbours are unrelated blocks.
    config = Config(windows=WindowConfig(mode="session"))
    log = Path(__file__).parent / "data" / "hdfs_sample.log"
    parser = get_parser("hdfs", config.parsing)
    miner = TemplateMiner(config.parsing)
    events = mine_events(
        read_lines(log), parser, miner, ParseStats(), source="s", max_continuation=0
    )
    bundle = train(list(make_windows(events, config.windows)), miner, config, "hdfs", "s")
    result = analyze(read_lines(log), "s", parser, bundle, threshold=-1.0)  # everything anomalous
    assert all(w.is_anomaly for w in result.windows)
    run = [
        c for w in result.windows for c in w.risk.breakdown if c.signal == "consecutive_anomalies"
    ]
    assert run and all(c.points == 0 for c in run)
