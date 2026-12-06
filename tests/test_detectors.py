from functools import cache
from pathlib import Path
from typing import get_args

import joblib
import numpy as np
import pytest

from logpulse.config import ModelConfig
from logpulse.detectors import DETECTORS, Detector, make_detector
from logpulse.features import Matrix

NAMES = sorted(DETECTORS)
RATES = np.array([50.0, 100, 200, 400, 800])  # mean events per window of five templates


def traffic(rng: np.random.Generator, n: int) -> Matrix:
    """Normal windows: Poisson counts that rise and fall together with load, as real traffic
    does. PCA needs that shared structure: on independent columns it keeps every component."""
    load = np.exp(rng.uniform(-1, 1, size=(n, 1)))
    return rng.poisson(RATES * load).astype(np.float64)


RNG = np.random.default_rng(0)
TRAIN, CALIBRATION, FRESH = traffic(RNG, 400), traffic(RNG, 100), traffic(RNG, 500)
SPIKES = RATES * (1 + 9 * np.eye(len(RATES)))  # row i: template i at 10x its usual level

# IsolationForest only splits inside the training range, so a value far beyond it scores like
# the most extreme training value: one template at 10x (or 100x) looks like a busy normal window.
IFOREST_MISSES_LONE_SPIKES = pytest.mark.xfail(
    strict=True, reason="iforest saturates at the training range; a lone spike is not isolated"
)


@cache
def calibrated(name: str) -> Detector:
    detector = make_detector(name).fit(TRAIN)
    detector.calibrate(CALIBRATION, 0.99)
    return detector


@pytest.mark.parametrize(
    "name",
    [pytest.param(n, marks=IFOREST_MISSES_LONE_SPIKES) if n == "iforest" else n for n in NAMES],
)
def test_lone_spikes_are_flagged(name: str) -> None:
    assert calibrated(name).predict(SPIKES).all()


@pytest.mark.parametrize("name", NAMES)
def test_normal_traffic_is_rarely_flagged(name: str) -> None:
    assert calibrated(name).predict(FRESH).mean() <= 0.05


def test_calibrate_sets_threshold_and_median() -> None:
    detector = make_detector("zscore").fit(TRAIN)
    assert detector.threshold is None and detector.median_ is None
    scores = detector.score(CALIBRATION)
    assert detector.calibrate(CALIBRATION, 0.99) == detector.threshold
    assert detector.threshold == pytest.approx(np.quantile(scores, 0.99), rel=1e-8)
    assert detector.median_ == np.median(scores)


@pytest.mark.parametrize("name", NAMES)
def test_predict_before_calibrate_raises(name: str) -> None:
    with pytest.raises(RuntimeError, match="calibrate"):
        make_detector(name).predict(TRAIN)


@pytest.mark.parametrize("name", NAMES)
def test_save_load_round_trip(name: str, tmp_path: Path) -> None:
    detector = calibrated(name)
    detector.save(tmp_path / "model.joblib")
    loaded = Detector.load(tmp_path / "model.joblib")
    assert type(loaded) is type(detector)
    assert (loaded.threshold, loaded.median_) == (detector.threshold, detector.median_)
    np.testing.assert_allclose(loaded.score(FRESH), detector.score(FRESH))


def test_load_rejects_files_that_are_not_detectors(tmp_path: Path) -> None:
    joblib.dump({"threshold": 1.0}, tmp_path / "model.joblib")
    with pytest.raises(TypeError, match="does not contain a LogPulse detector"):
        Detector.load(tmp_path / "model.joblib")


def test_make_detector_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="unknown detector 'lstm'"):
        make_detector("lstm")


def test_detectors_match_the_config_choices() -> None:
    assert set(DETECTORS) == set(get_args(ModelConfig.model_fields["detector"].annotation))


def test_threshold_is_median_plus_mads_with_a_quantile_fallback() -> None:
    detector = make_detector("zscore")
    scores = np.array([1.0, 2.0, 3.0, 4.0, 100.0])  # median 3, MAD 1
    assert detector.set_threshold(scores, 0.5, mads=10) == pytest.approx(13.0)
    assert detector.median_ == 3.0
    ties = np.array([0.0, 0.0, 0.0, 5.0])  # MAD 0: the median rule would alarm above 0
    assert detector.set_threshold(ties, 0.5, mads=10) == pytest.approx(
        np.quantile(ties, 0.5), abs=1e-8
    )
