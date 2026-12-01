"""Transparent, rule-based risk score (0-100) for one window.

Six signals each earn up to their weight in points, scaling linearly up to a configured
"full" value; the score is the rounded sum, capped at 100, and the breakdown shows where
every point came from. It is an estimate for triage, not a probability and not a failure
prediction. Weights and full values live in config.yaml, under ``risk``.
"""

from __future__ import annotations

from dataclasses import dataclass

from logpulse.config import RiskConfig, RiskLevels
from logpulse.schema import RiskLevel, RiskScore, SignalContribution


@dataclass(frozen=True)
class WindowSignals:
    """Everything the risk score looks at for one window, gathered by the pipeline."""

    anomaly_score: float  # detector score for the window (higher = more unusual)
    threshold: float  # detector alarm threshold
    score_median: float  # median out-of-fold detector score on training windows
    error_ratio: float  # (ERROR + CRITICAL) / total events in the window
    baseline_error_ratio: float  # mean error_ratio over training windows
    critical_events: int
    failure_events: int  # events whose template matches config.risk.failure_pattern
    unseen_templates: int  # distinct templates never seen in training
    consecutive_anomalies: int  # anomalous windows in a row ending here; 0 if this one isn't


def score_risk(signals: WindowSignals, config: RiskConfig) -> RiskScore:
    """Score one window; every point is itemised, so the score can be checked by hand."""
    s, w = signals, config.weights
    run = s.consecutive_anomalies
    breakdown = [
        _contribution(
            "anomaly_score",
            w.anomaly_score,
            _anomaly_strength(s),
            f"anomaly score {_num(s.anomaly_score)} vs alarm threshold {_num(s.threshold)}"
            f" (typical {_num(s.score_median)})",
        ),
        _contribution(
            "error_rate",
            w.error_rate,
            (s.error_ratio - s.baseline_error_ratio) / config.error_rate_increase_full,
            f"error rate {_pct(s.error_ratio)} vs {_pct(s.baseline_error_ratio)} in training",
        ),
        _contribution(
            "critical_events",
            w.critical_events,
            s.critical_events / config.critical_events_full,
            _plural(s.critical_events, "critical event"),
        ),
        _contribution(
            "repeated_failures",
            w.repeated_failures,
            # One failure is routine; it takes repeats to earn points.
            (s.failure_events - 1) / (config.repeated_failures_full - 1),
            _plural(s.failure_events, "timeout/failure event"),
        ),
        _contribution(
            "unseen_templates",
            w.unseen_templates,
            s.unseen_templates / config.unseen_templates_full,
            f"{_plural(s.unseen_templates, 'template')} never seen in training",
        ),
        _contribution(
            "consecutive_anomalies",
            w.consecutive_anomalies,
            # A lone anomalous window earns nothing here: this signal rewards persistence.
            (run - 1) / (config.consecutive_anomalies_full - 1),
            f"{_ordinal(run)} anomalous window in a row" if run else "not part of an anomalous run",
        ),
    ]
    breakdown.sort(key=lambda c: c.points, reverse=True)  # stable: ties keep config order
    tenths = round(10 * sum(c.points for c in breakdown))  # exact: each term is k / 10
    # Round half up, as a reader adds up the breakdown (round() would give 2.5 -> 2), and
    # from integers, so float noise can't tip a 29.5 across a level boundary.
    score = min(100, (tenths + 5) // 10)
    return RiskScore(score=score, level=risk_level(score, config.levels), breakdown=breakdown)


def risk_level(score: int, levels: RiskLevels) -> RiskLevel:
    """Each level starts at its configured score (defaults: MODERATE 30, HIGH 60, CRITICAL 80)."""
    if score >= levels.critical:
        return RiskLevel.CRITICAL
    if score >= levels.high:
        return RiskLevel.HIGH
    if score >= levels.moderate:
        return RiskLevel.MODERATE
    return RiskLevel.LOW


def _anomaly_strength(s: WindowSignals) -> float:
    """0 at the typical score, 0.5 at the alarm threshold, 1 one threshold-distance past it:
    crossing the threshold earns half the weight, how far past it earns the rest."""
    spread = s.threshold - s.score_median
    if spread <= 0:  # degenerate calibration (e.g. identical held-out scores): no scale
        return 1.0 if s.anomaly_score > s.threshold else 0.0
    return (s.anomaly_score - s.score_median) / (2 * spread)


def _contribution(signal: str, weight: float, strength: float, detail: str) -> SignalContribution:
    """Strength is clipped to [0, 1], so a signal never exceeds its weight or subtracts."""
    points = round(weight * min(max(strength, 0.0), 1.0), 1)
    return SignalContribution(signal=signal, points=points, max_points=weight, detail=detail)


def _num(x: float) -> str:
    """2-3 significant digits, but whole numbers from 100 up: PCA scores can reach thousands,
    and "1.23e+03" reads badly."""
    return f"{x:.3g}" if abs(x) < 100 else f"{x:.0f}"


def _pct(ratio: float) -> str:
    return f"{_num(100 * ratio)}%"


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _ordinal(n: int) -> str:
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"
