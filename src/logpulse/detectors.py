"""Unsupervised anomaly detectors behind one interface: fit / score / predict / save / load.

All of them score feature matrices from ``FeatureSpace`` (higher = more anomalous) and
share the same thresholding: a quantile of out-of-fold scores on training windows, so no
labels are needed. Counts are log-scaled first, because a jump from 0 to 5 matters more
than one from 500 to 505.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Self

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from logpulse.features import Matrix

Scores = NDArray[np.float64]


class Detector(ABC):
    name: ClassVar[str]

    def __init__(self) -> None:
        self.threshold: float | None = None
        self.median_: float | None = None  # typical out-of-fold score of training windows

    @abstractmethod
    def fit(self, X: Matrix) -> Self:
        """Learn what normal windows look like."""

    @abstractmethod
    def score(self, X: Matrix) -> Scores:
        """Anomaly score per row; higher is more unusual."""

    def calibrate(self, X: Matrix, quantile: float, mads: float | None = None) -> float:
        """Set the alarm threshold from normal windows this model was *not* fitted on."""
        return self.set_threshold(self.score(X), quantile, mads)

    def set_threshold(self, scores: Scores, quantile: float, mads: float | None = None) -> float:
        """Threshold from out-of-sample scores of normal windows.

        ``median + mads * MAD`` (median absolute deviation) when ``mads`` is given, else the
        ``quantile``; also the quantile when MAD is 0 (over half the scores tie), where the
        median rule would alarm on every window above typical.
        """
        median = float(np.median(scores))
        mad = float(np.median(np.abs(scores - median)))
        if mads is not None and mad > 0:
            self.threshold = median + mads * mad
        else:
            self.threshold = float(np.quantile(scores, quantile))
        # Rounding noise must not cross the threshold: identical training windows give
        # out-of-fold scores that differ only in the last bits.
        self.threshold += 1e-9 * max(1.0, abs(self.threshold))
        self.median_ = median
        return self.threshold

    def predict(self, X: Matrix) -> NDArray[np.bool_]:
        if self.threshold is None:
            raise RuntimeError(f"{self.name}: call calibrate() before predict()")
        return self.score(X) > self.threshold

    def save(self, path: Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> Detector:
        """Load a saved detector. joblib unpickles, so only load files you trust."""
        detector = joblib.load(path)
        if not isinstance(detector, Detector):
            raise TypeError(f"{path} does not contain a LogPulse detector")
        return detector


class ZScoreDetector(Detector):
    """Statistical baseline: the largest per-feature z-score against the training windows."""

    name = "zscore"
    MIN_STD = 0.1  # in log1p units, so a feature that never varied can't divide by ~0

    def fit(self, X: Matrix) -> Self:
        logged = np.log1p(X)
        self.mean_ = logged.mean(axis=0)
        self.std_ = np.maximum(logged.std(axis=0), self.MIN_STD)
        return self

    def zscores(self, X: Matrix) -> Matrix:
        """Per-feature deviations, also used to explain which features drove a score."""
        return np.asarray((np.log1p(X) - self.mean_) / self.std_, dtype=np.float64)

    def score(self, X: Matrix) -> Scores:
        return np.asarray(np.abs(self.zscores(X)).max(axis=1), dtype=np.float64)


class IsolationForestDetector(Detector):
    """Random trees isolate unusual windows in fewer splits than normal ones."""

    name = "iforest"

    def __init__(self, n_estimators: int = 200, seed: int = 42) -> None:
        super().__init__()
        self.model = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=-1)

    def fit(self, X: Matrix) -> Self:
        self.model.fit(np.log1p(X))
        return self

    def score(self, X: Matrix) -> Scores:
        return np.asarray(-self.model.score_samples(np.log1p(X)), dtype=np.float64)


class PCADetector(Detector):
    """Reconstruction error (squared prediction error) after projecting onto the principal
    components of normal windows: the classic log-anomaly method of Xu et al. (SOSP 2009)."""

    name = "pca"

    def __init__(self, variance: float = 0.95) -> None:
        super().__init__()
        self.variance = variance

    def fit(self, X: Matrix) -> Self:
        scaled = np.log1p(X)
        self.scaler = StandardScaler().fit(scaled)
        scaled = self.scaler.transform(scaled)
        # Identical training windows (normal HDFS blocks often are) leave no variance to
        # project onto: with zero components the reconstruction is the mean itself.
        varies = scaled.var(axis=0).sum() > 1e-12  # centring leaves ~1e-17 noise, not variance
        self.pca = (
            PCA(n_components=self.variance, svd_solver="full").fit(scaled) if varies else None
        )
        return self

    def score(self, X: Matrix) -> Scores:
        scaled = self.scaler.transform(np.log1p(X))
        if self.pca is None:
            return np.asarray((scaled**2).sum(axis=1), dtype=np.float64)
        rebuilt = self.pca.inverse_transform(self.pca.transform(scaled))
        return np.asarray(((scaled - rebuilt) ** 2).sum(axis=1), dtype=np.float64)


DETECTORS: dict[str, type[Detector]] = {
    d.name: d for d in (ZScoreDetector, IsolationForestDetector, PCADetector)
}


def make_detector(name: str) -> Detector:
    if name not in DETECTORS:
        raise ValueError(f"unknown detector {name!r} (known: {', '.join(DETECTORS)})")
    return DETECTORS[name]()
