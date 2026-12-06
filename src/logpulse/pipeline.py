"""Glue shared by the commands: events -> windows -> features -> detector, and the saved model."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np

from logpulse.config import Config, WindowConfig
from logpulse.detectors import Detector, make_detector
from logpulse.explain import cooccurrence
from logpulse.features import FeatureSpace, Matrix
from logpulse.parsing.formats import LineParser
from logpulse.parsing.reader import iter_events
from logpulse.parsing.templates import TemplateMiner
from logpulse.schema import LogEvent, ParseStats
from logpulse.windows import Window

CALIBRATION_FOLDS = 5  # contiguous blocks for out-of-fold threshold calibration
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


def fit_detector(X: Matrix, name: str, quantile: float, mads: float | None = None) -> Detector:
    """Fit on all of ``X``; set the alarm threshold from out-of-fold scores.

    ``X`` is cut into CALIBRATION_FOLDS contiguous blocks and each block is scored by a model
    fitted on the others, so every training window gets an out-of-sample score and the
    threshold comes from all of them (``Detector.set_threshold``). Scoring the windows a model
    was fitted on is optimistic, and a small held-out slice turns a 99th percentile into a guess
    (24 calibration windows gave 23% false alarms on a small log during development).
    """
    if len(X) < MIN_TRAINING_WINDOWS:
        raise ValueError(
            f"need at least {MIN_TRAINING_WINDOWS} windows to train, got {len(X)}: "
            "use a longer log or smaller windows"
        )
    scores = np.empty(len(X))
    for block in np.array_split(np.arange(len(X)), CALIBRATION_FOLDS):
        others = np.ones(len(X), dtype=bool)
        others[block] = False
        scores[block] = make_detector(name).fit(X[others]).score(X[block])
    detector = make_detector(name).fit(X)
    detector.set_threshold(scores, quantile, mads)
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
    cooccur: dict[int, list[int]]  # template -> templates that usually share its window
    trained_on: dict[str, str | int]
    created: datetime
    logpulse_version: str


def train(
    windows: list[Window], miner: TemplateMiner, config: Config, fmt: str, source: str
) -> ModelBundle:
    """Fit the configured detector on ``windows``, assumed to be (mostly) normal activity."""
    space = FeatureSpace.fit(windows, sessions=config.windows.mode == "session")
    X = space.transform(windows)
    model = config.model
    detector = fit_detector(X, model.detector, model.threshold_quantile, model.threshold_mads)
    return ModelBundle(
        config=config,
        format=fmt,
        miner_state=miner.state(),
        features=space,
        detector=detector,
        feature_mean=X.mean(axis=0),
        feature_std=X.std(axis=0),
        cooccur=cooccurrence(windows),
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
