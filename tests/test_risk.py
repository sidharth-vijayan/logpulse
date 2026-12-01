from dataclasses import replace

import pytest

from logpulse.config import RiskConfig, RiskLevels, RiskWeights
from logpulse.risk import WindowSignals, risk_level, score_risk
from logpulse.schema import RiskLevel, RiskScore

DEFAULTS = RiskConfig()
SIGNALS = list(RiskWeights.model_fields)

# Binary-exact numbers, so expected points need no float tolerance.
QUIET = WindowSignals(
    anomaly_score=0.5,
    threshold=0.75,
    score_median=0.5,
    error_ratio=0.0,
    baseline_error_ratio=0.0,
    critical_events=0,
    failure_events=0,
    unseen_templates=0,
    consecutive_anomalies=0,
)
# The change that brings each signal exactly to full strength under the default config.
SATURATING: dict[str, dict[str, float]] = {
    "anomaly_score": {"anomaly_score": 1.0},  # one threshold-distance past the threshold
    "error_rate": {"error_ratio": 0.25},
    "critical_events": {"critical_events": 3},
    "repeated_failures": {"failure_events": 10},
    "unseen_templates": {"unseen_templates": 3},
    "consecutive_anomalies": {"consecutive_anomalies": 3},
}
LOUD = replace(QUIET, **{k: v for change in SATURATING.values() for k, v in change.items()})


def points(result: RiskScore) -> dict[str, float]:
    return {c.signal: c.points for c in result.breakdown}


def details(result: RiskScore) -> dict[str, str]:
    return {c.signal: c.detail for c in result.breakdown}


def test_quiet_window_scores_zero_and_low() -> None:
    result = score_risk(QUIET, DEFAULTS)
    assert result.score == 0
    assert result.level is RiskLevel.LOW
    assert set(points(result).values()) == {0.0}


@pytest.mark.parametrize(("signal", "change"), SATURATING.items())
def test_each_signal_alone_at_saturation_earns_exactly_its_weight(
    signal: str, change: dict[str, float]
) -> None:
    weight = getattr(DEFAULTS.weights, signal)
    result = score_risk(replace(QUIET, **change), DEFAULTS)
    assert points(result)[signal] == weight
    assert result.score == weight
    # Strength is clipped: ten times past saturation earns no more.
    far_past = replace(QUIET, **{k: 10 * v for k, v in change.items()})
    assert score_risk(far_past, DEFAULTS).score == weight


@pytest.mark.parametrize(
    ("change", "signal", "expected"),
    [
        ({"anomaly_score": 0.75}, "anomaly_score", 17.5),  # at the alarm threshold: half
        ({"anomaly_score": 0.25}, "anomaly_score", 0.0),  # below the typical score
        ({"error_ratio": 0.125}, "error_rate", 10.0),  # half of the 0.25 increase
        ({"error_ratio": 0.1, "baseline_error_ratio": 0.2}, "error_rate", 0.0),  # fewer than usual
        ({"critical_events": 1}, "critical_events", 5.0),
        ({"failure_events": 1}, "repeated_failures", 0.0),  # a single failure earns nothing
        ({"failure_events": 4}, "repeated_failures", 3.3),  # 3/9 of 10, rounded to 0.1
        ({"unseen_templates": 2}, "unseen_templates", 6.7),
        ({"consecutive_anomalies": 1}, "consecutive_anomalies", 0.0),  # a lone anomalous window
        ({"consecutive_anomalies": 2}, "consecutive_anomalies", 5.0),
    ],
)
def test_signals_scale_linearly_up_to_full(
    change: dict[str, float], signal: str, expected: float
) -> None:
    assert points(score_risk(replace(QUIET, **change), DEFAULTS))[signal] == expected


def test_custom_weights_and_full_values_are_honoured() -> None:
    config = RiskConfig(
        weights=RiskWeights(
            anomaly_score=40,
            error_rate=30,
            critical_events=20,
            repeated_failures=5,
            unseen_templates=3,
            consecutive_anomalies=2,
        ),
        error_rate_increase_full=0.5,
        critical_events_full=4,
        repeated_failures_full=5,
        unseen_templates_full=8,
        consecutive_anomalies_full=7,
    )
    # Every signal at half of its custom full value earns half of its custom weight.
    signals = replace(
        QUIET,
        anomaly_score=0.75,
        error_ratio=0.25,
        critical_events=2,
        failure_events=3,
        unseen_templates=4,
        consecutive_anomalies=4,
    )
    result = score_risk(signals, config)
    assert points(result) == {
        "anomaly_score": 20.0,
        "error_rate": 15.0,
        "critical_events": 10.0,
        "repeated_failures": 2.5,
        "unseen_templates": 1.5,
        "consecutive_anomalies": 1.0,
    }
    assert {c.signal: c.max_points for c in result.breakdown} == config.weights.model_dump()
    assert result.score == 50
    assert result.level is RiskLevel.MODERATE


def test_total_is_capped_at_100() -> None:
    assert score_risk(LOUD, DEFAULTS).score == 100  # default weights sum to exactly 100
    heavy = RiskConfig(weights=RiskWeights(**dict.fromkeys(SIGNALS, 30)))
    result = score_risk(LOUD, heavy)
    assert sum(points(result).values()) == 180
    assert result.score == 100
    assert result.level is RiskLevel.CRITICAL


@pytest.mark.parametrize(
    ("score", "level"),
    [
        (0, RiskLevel.LOW),
        (29, RiskLevel.LOW),
        (30, RiskLevel.MODERATE),
        (59, RiskLevel.MODERATE),
        (60, RiskLevel.HIGH),
        (79, RiskLevel.HIGH),
        (80, RiskLevel.CRITICAL),
        (100, RiskLevel.CRITICAL),
    ],
)
def test_level_boundaries_with_default_levels(score: int, level: RiskLevel) -> None:
    assert risk_level(score, RiskLevels()) is level


@pytest.mark.parametrize("median", [0.75, 0.9])  # threshold equal to, then below, the median
@pytest.mark.parametrize(("score", "expected"), [(0.8, 35.0), (0.75, 0.0), (0.1, 0.0)])
def test_degenerate_threshold_is_all_or_nothing(
    median: float, score: float, expected: float
) -> None:
    signals = replace(QUIET, anomaly_score=score, threshold=0.75, score_median=median)
    assert points(score_risk(signals, DEFAULTS))["anomaly_score"] == expected


def test_breakdown_lists_all_six_signals_sorted_and_adds_up_to_the_score() -> None:
    signals = replace(
        QUIET,
        anomaly_score=0.75,
        error_ratio=0.1,
        critical_events=1,
        failure_events=4,
        unseen_templates=2,
        consecutive_anomalies=2,
    )
    result = score_risk(signals, DEFAULTS)
    assert sorted(c.signal for c in result.breakdown) == sorted(SIGNALS)
    earned = [c.points for c in result.breakdown]
    assert earned == sorted(earned, reverse=True)
    assert abs(sum(earned) - result.score) <= 0.5
    assert all(c.max_points == getattr(DEFAULTS.weights, c.signal) for c in result.breakdown)


def test_half_points_round_up() -> None:
    # 2.5 points: round() would go to the even neighbour, 2; a reader adding up expects 3.
    assert score_risk(replace(QUIET, error_ratio=0.03125), DEFAULTS).score == 3


def test_details_read_as_plain_english() -> None:
    signals = WindowSignals(
        anomaly_score=0.71,
        threshold=0.62,
        score_median=0.45,
        error_ratio=0.42,
        baseline_error_ratio=0.03,
        critical_events=4,
        failure_events=12,
        unseen_templates=2,
        consecutive_anomalies=3,
    )
    assert details(score_risk(signals, DEFAULTS)) == {
        "anomaly_score": "anomaly score 0.71 vs alarm threshold 0.62 (typical 0.45)",
        "error_rate": "error rate 42% vs 3% in training",
        "critical_events": "4 critical events",
        "repeated_failures": "12 timeout/failure events",
        "unseen_templates": "2 templates never seen in training",
        "consecutive_anomalies": "3rd anomalous window in a row",
    }


@pytest.mark.parametrize(
    ("change", "signal", "detail"),
    [
        (
            {"anomaly_score": 1234.4, "threshold": 150.0, "score_median": 20.0},
            "anomaly_score",
            "anomaly score 1234 vs alarm threshold 150 (typical 20)",
        ),
        ({"error_ratio": 0.004}, "error_rate", "error rate 0.4% vs 0% in training"),
        ({"critical_events": 1}, "critical_events", "1 critical event"),
        ({"consecutive_anomalies": 0}, "consecutive_anomalies", "not part of an anomalous run"),
        ({"consecutive_anomalies": 1}, "consecutive_anomalies", "1st anomalous window in a row"),
        ({"consecutive_anomalies": 12}, "consecutive_anomalies", "12th anomalous window in a row"),
        ({"consecutive_anomalies": 22}, "consecutive_anomalies", "22nd anomalous window in a row"),
    ],
)
def test_detail_wording_edge_cases(change: dict[str, float], signal: str, detail: str) -> None:
    assert details(score_risk(replace(QUIET, **change), DEFAULTS))[signal] == detail
