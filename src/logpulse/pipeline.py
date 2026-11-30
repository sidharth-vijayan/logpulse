"""Glue shared by the commands: events -> windows -> features -> detector, and the saved model."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import joblib

from logpulse.config import Config, WindowConfig
from logpulse.detectors import Detector, make_detector
from logpulse.features import FeatureSpace, Matrix
from logpulse.parsing.formats import LineParser
from logpulse.parsing.reader import iter_events
from logpulse.parsing.templates import TemplateMiner
from logpulse.schema import LogEvent, ParseStats
from logpulse.windows import Window

CALIBRATION_SHARE = 0.2  # newest share of training windows, held out to set the threshold
MIN_TRAINING_WINDOWS = 10


def mine_events(
    lines: Iterable[str],
    parser: LineParser,
    miner: TemplateMiner,
    stats: ParseStats,
    *,
    source: str,
    max_continuation: int,
) -> Iterator[LogEvent]:
    """Parse lines into events and give each its Drain3 template."""
    for event in iter_events(
        lines, parser, stats, source=source, max_continuation=max_continuation
    ):
        yield miner.add(event)


def describe_windows(config: WindowConfig) -> str:
    if config.mode == "session":
        return f"sessions keyed by {config.session_key}"
    if config.mode == "fixed":
        return f"fixed {config.size_seconds} s windows"
    return f"sliding {config.size_seconds} s windows every {config.step_seconds} s"


def fit_detector(X: Matrix, name: str, quantile: float) -> Detector:
    """Fit on the older windows; set the alarm threshold on the newest CALIBRATION_SHARE.

    Calibrating on windows the model never saw keeps the threshold honest: in-sample scores
    are optimistically low for models that fit their training data closely (PCA, z-score).
    """
    if len(X) < MIN_TRAINING_WINDOWS:
        raise ValueError(
            f"need at least {MIN_TRAINING_WINDOWS} windows to train, got {len(X)}: "
            "use a longer log or smaller windows"
        )
    n_calibration = max(1, int(len(X) * CALIBRATION_SHARE))
    detector = make_detector(name).fit(X[:-n_calibration])
    detector.calibrate(X[-n_calibration:], quantile)
    return detector


@dataclass
class ModelBundle:
    """Everything needed to score new logs exactly the way the training data was scored."""

    config: Config
    format: str
    miner_state: bytes  # Drain3 state, so template ids stay stable between train and analyze
    features: FeatureSpace
    detector: Detector
    feature_mean: Matrix  # per-column mean over training windows: baselines for explanations
    feature_std: Matrix
    trained_on: dict[str, str | int]
    created: datetime
    logpulse_version: str


def train(
    windows: list[Window], miner: TemplateMiner, config: Config, fmt: str, source: str
) -> ModelBundle:
    """Fit the configured detector on ``windows``, assumed to be (mostly) normal activity."""
    space = FeatureSpace.fit(windows)
    X = space.transform(windows)
    detector = fit_detector(X, config.model.detector, config.model.threshold_quantile)
    return ModelBundle(
        config=config,
        format=fmt,
        miner_state=miner.state(),
        features=space,
        detector=detector,
        feature_mean=X.mean(axis=0),
        feature_std=X.std(axis=0),
        trained_on={
            "source": source,
            "windows": len(windows),
            "templates": len(space.template_ids),
        },
        created=datetime.now(),
        logpulse_version=version("logpulse"),
    )


def save_bundle(bundle: ModelBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)


def load_bundle(path: Path) -> ModelBundle:
    """Load a trained model. joblib unpickles, which can run code: only load files you trust."""
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise ValueError(f"{path} is not a LogPulse model")
    return bundle
