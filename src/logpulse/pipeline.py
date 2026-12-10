"""Glue shared by the commands: events -> windows -> features -> detector, and the saved model."""

from __future__ import annotations

import hashlib
import json
import subprocess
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
    """Save the model, plus a JSON model card beside it (``model.joblib`` -> ``model.json``).

    The card says what the model is and what it was trained on, readable without unpickling
    the model; its ``model_sha256`` ties it to this exact model file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    card = {
        "model_file": path.name,
        "model_sha256": file_sha256(path),
        "logpulse_version": bundle.logpulse_version,
        "git_commit": git_commit(),
        "created": bundle.created.isoformat(timespec="seconds"),
        "format": bundle.format,
        "detector": bundle.detector.name,
        "threshold": bundle.detector.threshold,
        "windows": describe_windows(bundle.config.windows),
        "trained_on": bundle.trained_on,
        "config": bundle.config.model_dump(mode="json"),
    }
    card_path(path).write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")


def card_path(model: Path) -> Path:
    return model.with_suffix(".json")


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git_commit() -> str | None:
    """LogPulse's checked-out commit (``-dirty`` with local changes); None outside a git clone."""
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
            cwd=Path(__file__).parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def load_bundle(path: Path) -> ModelBundle:
    """Load a trained model. joblib unpickles, which can run code: only load files you trust."""
    bundle = joblib.load(path)
    if not isinstance(bundle, ModelBundle):
        raise ValueError(f"{path} is not a LogPulse model")
    return bundle
