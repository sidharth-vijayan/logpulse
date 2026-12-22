from datetime import datetime, timedelta

import numpy as np
import pytest

from logpulse.prediction import (
    FailurePredictor,
    GradientBoostingPredictor,
    lead_times,
    prediction_set,
)
from logpulse.windows import Window

T0 = datetime(2005, 6, 3, 15, 0)
MINUTE = timedelta(minutes=1)
# Ten-minute windows; none starts at minute 30 (empty windows are never emitted), and the
# windows at minutes 50 and 60 contain tagged lines.
STARTS = [0, 10, 20, 40, 50, 60, 70, 80, 90]
FAILING = {50, 60}


def windows() -> list[Window]:
    return [
        Window(
            key=str(m),
            start=T0 + m * MINUTE,
            end=T0 + (m + 10) * MINUTE,
            labelled=int(m in FAILING),
        )
        for m in STARTS
    ]


def by_start(values: np.ndarray) -> dict[int, object]:
    return dict(zip(STARTS, values.tolist(), strict=True))


def test_targets_look_ahead_by_time_across_gaps() -> None:
    data = prediction_set(windows(), np.ones((len(STARTS), 1)), 30 * MINUTE, 20 * MINUTE)
    # Window 20 ends at 30: the next 30 minutes hold windows 40 and 50, and 50 fails.
    assert by_start(data.failed) == {
        0: False, 10: False, 20: True, 40: True, 50: True, 60: False, 70: False, 80: False,
        90: False,
    }  # fmt: skip
    # Only windows whose horizon ends before the log does have a known target.
    assert [m for m, seen in by_start(data.observed).items() if seen] == [0, 10, 20, 40, 50, 60]


def test_quiet_windows_onsets_and_lookback_sums() -> None:
    data = prediction_set(windows(), np.ones((len(STARTS), 1)), 30 * MINUTE, 20 * MINUTE)
    # The lookback holds the windows that started within 20 minutes, up to this one.
    assert [m for m, q in by_start(data.quiet).items() if q] == [0, 10, 20, 40, 80, 90]
    assert [m for m, o in by_start(data.onset).items() if o] == [50]  # 60 continues it
    lookback_sum = by_start(data.features[:, 1])
    assert lookback_sum[10] == 2  # windows 0 and 10
    assert lookback_sum[40] == 1  # window 20 is exactly 20 minutes back: outside


def test_lead_time_is_the_earliest_warning_within_the_horizon() -> None:
    data = prediction_set(windows(), np.ones((len(STARTS), 1)), 30 * MINUTE, 20 * MINUTE)

    def warn(*minutes: int) -> np.ndarray:
        return np.array([m in minutes for m in STARTS])

    # Window 0 ends 40 minutes before the failure at 50: too early for a 30-minute horizon.
    assert lead_times(data, warn(0, 20, 40), 30 * MINUTE) == [20 * MINUTE]
    assert lead_times(data, warn(0), 30 * MINUTE) == [None]
    # A "warning" from a failing window is not a warning about a new failure.
    assert lead_times(data, warn(60), 30 * MINUTE) == [None]


def test_sessions_are_rejected() -> None:
    with pytest.raises(ValueError, match="time windows"):
        prediction_set([Window(key="blk_1")], np.ones((1, 1)), MINUTE, MINUTE)


def test_gradient_boosting_learns_a_clear_pattern() -> None:
    rng = np.random.default_rng(0)
    X = rng.poisson(2, size=(400, 3)).astype(float)
    y = X[:, 0] > 3  # failures follow windows where the first template is frequent
    predictor: FailurePredictor = GradientBoostingPredictor(horizon=timedelta(hours=1))
    predictor.fit(X[:300], y[:300])
    proba = predictor.predict_proba(X[300:])
    assert proba.shape == (100,) and ((proba >= 0) & (proba <= 1)).all()
    assert ((proba > 0.5) == y[300:]).mean() > 0.95
