import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from logpulse.config import Config, WindowConfig
from logpulse.parsing.formats import get_parser
from logpulse.parsing.reader import read_lines
from logpulse.parsing.templates import TemplateMiner
from logpulse.pipeline import (
    MIN_TRAINING_WINDOWS,
    card_path,
    describe_windows,
    file_sha256,
    fit_detector,
    load_bundle,
    mine_events,
    save_bundle,
    train,
)
from logpulse.schema import ParseStats
from logpulse.windows import Window, make_windows

DATA = Path(__file__).parent / "data"
SESSIONS = Config(windows=WindowConfig(mode="session"))


def sample_windows() -> tuple[list[Window], TemplateMiner]:
    miner = TemplateMiner(SESSIONS.parsing)
    events = mine_events(
        read_lines(DATA / "hdfs_sample.log"),
        get_parser("hdfs", SESSIONS.parsing),
        miner,
        ParseStats(),
        source="hdfs_sample.log",
        max_continuation=200,
    )
    return list(make_windows(events, SESSIONS.windows)), miner


def test_train_save_and_load_round_trip(tmp_path: Path) -> None:
    windows, miner = sample_windows()
    bundle = train(windows, miner, SESSIONS, "hdfs", "hdfs_sample.log")
    assert bundle.detector.threshold is not None
    assert bundle.trained_on["windows"] == 100
    assert bundle.feature_mean.shape == (len(bundle.features.columns),)

    path = tmp_path / "models" / "model.joblib"
    save_bundle(bundle, path)
    loaded = load_bundle(path)
    X = loaded.features.transform(windows[:5])
    np.testing.assert_allclose(loaded.detector.score(X), bundle.detector.score(X))
    # the saved Drain3 state gives the same template ids back
    assert (
        TemplateMiner(SESSIONS.parsing, state=loaded.miner_state).templates() == miner.templates()
    )
    # the model card describes this exact file, readable without unpickling it
    card = json.loads(card_path(path).read_text(encoding="utf-8"))
    assert card["model_sha256"] == file_sha256(path)
    assert card["detector"] == bundle.detector.name
    assert card["trained_on"]["windows"] == 100
    assert card["config"]["windows"]["mode"] == "session"


def test_load_rejects_files_that_are_not_models(tmp_path: Path) -> None:
    path = tmp_path / "other.joblib"
    joblib.dump({"not": "a model"}, path)
    with pytest.raises(ValueError, match="not a LogPulse model"):
        load_bundle(path)


def test_fit_detector_needs_enough_windows() -> None:
    with pytest.raises(ValueError, match=f"at least {MIN_TRAINING_WINDOWS} windows"):
        fit_detector(np.ones((MIN_TRAINING_WINDOWS - 1, 3)), "zscore", 0.99)


def test_fit_detector_sets_threshold_from_held_out_windows() -> None:
    X = np.random.default_rng(1).poisson(5, size=(100, 4)).astype(float)
    detector = fit_detector(X, "zscore", 0.9)
    assert detector.threshold is not None
    assert detector.median_ is not None
    assert detector.threshold >= detector.median_


def test_describe_windows() -> None:
    assert describe_windows(WindowConfig()) == "sliding 300 s windows every 60 s"
    assert describe_windows(WindowConfig(mode="fixed", size_seconds=60)) == "fixed 60 s windows"
    assert describe_windows(WindowConfig(mode="session")) == r"sessions keyed by blk_-?\d+"
