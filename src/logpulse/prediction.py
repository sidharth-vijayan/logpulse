"""Supervised failure prediction: does a failure follow a window within a horizon?

The detectors ask whether a window looks unusual now. Prediction asks whether a failure comes
*after* a window, which needs labelled failure history. BGL has one: its administrators tagged
alert lines, so here a window "fails" when it contains a tagged line.

This is a study, not a feature: ``scripts/prediction_study.py`` measures it on BGL against
simple rules, and docs/prediction-study.md reports that it barely beats chance there. Nothing in
``analyze``, ``report`` or ``watch`` uses it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier

from logpulse.features import Matrix
from logpulse.windows import Window


class FailurePredictor(Protocol):
    horizon: timedelta  # how far ahead a prediction looks

    def fit(self, features: Matrix, failed_within_horizon: NDArray[np.bool_]) -> None:
        """Learn from windows labelled with whether a failure followed within ``horizon``."""
        ...

    def predict_proba(self, features: Matrix) -> NDArray[np.float64]:
        """Probability, per window, that a failure follows within ``horizon``."""
        ...


class GradientBoostingPredictor:
    """``FailurePredictor`` on scikit-learn's histogram gradient boosting.

    Trees can combine signals (this template *and* rising errors) where a linear model only
    adds them up, need no scaling of the count features, and train in seconds on thousands of
    columns. Failures are the minority class, hence ``class_weight="balanced"``.
    """

    def __init__(self, horizon: timedelta, seed: int = 0) -> None:
        self.horizon = horizon
        self.model = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)

    def fit(self, features: Matrix, failed_within_horizon: NDArray[np.bool_]) -> None:
        self.model.fit(features, failed_within_horizon)

    def predict_proba(self, features: Matrix) -> NDArray[np.float64]:
        return np.asarray(self.model.predict_proba(features)[:, 1], dtype=np.float64)


@dataclass(frozen=True)
class PredictionSet:
    """One row per time window, in time order."""

    features: Matrix  # the window's features, then their sums over the lookback
    failed: NDArray[np.bool_]  # a failing window starts within the horizon after this one ends
    observed: NDArray[np.bool_]  # the log runs on for the whole horizon, so ``failed`` is known
    failing: NDArray[np.bool_]  # this window contains a tagged line
    quiet: NDArray[np.bool_]  # no failing window in the lookback, this one included
    onset: NDArray[np.bool_]  # failing after a quiet lookback: a new failure starts here
    start: NDArray[np.datetime64]
    end: NDArray[np.datetime64]


def prediction_set(
    windows: Sequence[Window], features: Matrix, horizon: timedelta, lookback: timedelta
) -> PredictionSet:
    """Targets and lookback features for time windows in time order (``features[i]`` is
    ``windows[i]``).

    Empty windows are never emitted, so neighbours are found by time, not by position: the
    lookback is every window that started within ``lookback`` up to and including this one,
    and the target looks at windows starting in ``[end, end + horizon)``.
    """
    if any(w.start is None or w.end is None for w in windows):
        raise ValueError("prediction needs time windows, not sessions")
    start = np.array([w.start for w in windows], dtype="datetime64[us]")
    end = np.array([w.end for w in windows], dtype="datetime64[us]")
    failing = np.array([w.labelled > 0 for w in windows], dtype=bool)
    rows = np.arange(len(windows))

    first = np.searchsorted(start, start - np.timedelta64(lookback), side="right")
    sums = np.vstack([np.zeros((1, features.shape[1])), np.cumsum(features, axis=0)])
    history = sums[rows + 1] - sums[first]
    fails = np.concatenate([[0], np.cumsum(failing)])
    before = fails[rows] - fails[first]  # failing windows in the lookback before this one

    ahead = np.timedelta64(horizon)
    lo = np.searchsorted(start, end, side="left")
    hi = np.searchsorted(start, end + ahead, side="left")
    return PredictionSet(
        features=np.hstack([features, history]),
        failed=fails[hi] - fails[lo] > 0,
        observed=end + ahead <= end[-1] if len(end) else np.zeros(0, dtype=bool),
        failing=failing,
        quiet=~failing & (before == 0),
        onset=failing & (before == 0),
        start=start,
        end=end,
    )


def lead_times(
    data: PredictionSet, warned: NDArray[np.bool_], horizon: timedelta
) -> list[timedelta | None]:
    """For each new failure (onset), how long before it the earliest warning came, or None.

    A warning is a quiet window in ``warned``; it covers ``[end, end + horizon)``. The lead is
    measured from the warning window's end to the start of the failing window, so it is a
    lower bound: the failure itself can come up to one window length later.
    """
    warning_ends = data.end[warned & data.quiet]
    ahead = np.timedelta64(horizon)
    leads: list[timedelta | None] = []
    for onset in data.start[data.onset]:
        early = warning_ends[(warning_ends <= onset) & (onset - warning_ends < ahead)]
        leads.append((onset - early.min()).item() if len(early) else None)
    return leads
