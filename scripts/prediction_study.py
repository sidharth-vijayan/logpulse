"""Failure-prediction study on BGL: is there a warning in the logs before a failure?

    python scripts/prediction_study.py [--data-dir data] [--cache-dir data/cache]

Writes results/prediction.json and results/prediction.md; docs/prediction-study.md discusses
them. BGL is cut into 10-minute windows. A window fails when it holds a line the BGL admins
tagged as an alert. For each window the question is whether a failure follows within a horizon
(1, 6 or 12 hours), asked two ways:

- "new failure": only windows with no failure in the past hour, so a hit is a real warning
  and not the observation that something is already broken;
- "any window": every window, compared with the rule "failing now, so failing soon".

The split is by time, like ``logpulse benchmark``: the model is fitted on the oldest 45% of
windows, each scorer's threshold is the one with the best F1 on the next 15%, and the last 40%
is the test set.
"""

from __future__ import annotations

import argparse
import json
import platform
from collections.abc import Sequence
from datetime import datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from logpulse.config import Config, WindowConfig
from logpulse.detectors import make_detector
from logpulse.evaluate import DATASETS, TRAIN_SHARE, DatasetSpec, load_windows
from logpulse.features import FeatureSpace
from logpulse.prediction import GradientBoostingPredictor, PredictionSet, lead_times, prediction_set

WINDOW = timedelta(minutes=10)
LOOKBACK = timedelta(hours=1)  # features sum this much history; "new failure" needs it quiet
HORIZONS = (timedelta(hours=1), timedelta(hours=6), timedelta(hours=12))
VALIDATION_SHARE = 0.25  # of the training period, its newest part: picks the thresholds
QUESTIONS = ("new failure", "any window")


def run(
    log: Path,
    cache_dir: Path | None,
    window: timedelta = WINDOW,
    lookback: timedelta = LOOKBACK,
    horizons: Sequence[timedelta] = HORIZONS,
) -> dict[str, Any]:
    seconds = int(window.total_seconds())
    spec = DatasetSpec(log.name, None, "bgl", WindowConfig(mode="fixed", size_seconds=seconds))
    windows, stats, n_templates, _ = load_windows(log, spec, Config(), cache_dir)
    n = len(windows)
    n_train = int(n * TRAIN_SHARE)
    n_fit = int(n_train * (1 - VALIDATION_SHARE))
    index = np.arange(n)
    fit_part, val_part, test_part = (
        index < n_fit,
        (index >= n_fit) & (index < n_train),
        index >= n_train,
    )

    space = FeatureSpace.fit(windows[:n_fit])  # vocabulary from the fitting part only
    features = space.transform(windows)
    failing = np.array([w.labelled > 0 for w in windows], dtype=bool)
    # Detection as prediction: LogPulse's default detector, fitted on failure-free windows.
    anomaly = make_detector("pca").fit(features[fit_part & ~failing]).score(features)
    errors_last_hour = features.shape[1] + space.columns.index("errors")  # its lookback column
    test_start, log_end = windows[n_train].start, windows[-1].end
    assert test_start is not None and log_end is not None
    test_days = (log_end - test_start) / timedelta(days=1)

    rows = []
    for horizon in horizons:
        data = prediction_set(windows, features, horizon, lookback)
        for question in QUESTIONS:
            new_failure = question == "new failure"
            eligible = (data.quiet if new_failure else np.ones(n, dtype=bool)) & data.observed
            fit, val, test = eligible & fit_part, eligible & val_part, eligible & test_part
            if len(set(data.failed[fit].tolist())) < 2:
                continue  # nothing to learn from (only in tiny logs)
            model = GradientBoostingPredictor(horizon)
            model.fit(data.features[fit], data.failed[fit])
            scorers = {
                "gradient boosting": model.predict_proba(data.features),
                "LogPulse anomaly score": anomaly,
                "errors in the last hour": data.features[:, errors_last_hour],
            }
            if not new_failure:
                scorers["failing now"] = data.failing.astype(np.float64)
            for name, scores in scorers.items():
                row = _evaluate(data, scores, val, test, horizon, test_days)
                threshold = row.pop("threshold")  # may be inf: not for the JSON
                if new_failure:
                    row |= _warnings(data, scores >= threshold, test, test_part, horizon)
                rows.append({"horizon_hours": horizon / timedelta(hours=1), "question": question,
                             "scorer": name, **row})  # fmt: skip
    return {
        "dataset": "bgl",
        "lines": stats.lines,
        "templates": n_templates,
        "windows": n,
        "window_minutes": window / timedelta(minutes=1),
        "lookback_minutes": lookback / timedelta(minutes=1),
        "test_days": round(test_days, 1),
        "rows": rows,
        "created": datetime.now().replace(microsecond=0).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "scikit-learn": version("scikit-learn"),
        },
    }


def _evaluate(
    data: PredictionSet,
    scores: NDArray[np.float64],
    val: NDArray[np.bool_],
    test: NDArray[np.bool_],
    horizon: timedelta,
    test_days: float,
) -> dict[str, Any]:
    threshold = _best_threshold(data.failed[val], scores[val])
    y, predicted = data.failed[test], scores[test] >= threshold
    hits = int((predicted & y).sum())
    precision = hits / max(int(predicted.sum()), 1)
    recall = hits / max(int(y.sum()), 1)
    both = 0 < y.sum() < len(y)
    row: dict[str, Any] = {
        "test_windows": int(test.sum()),
        "base_rate": round(float(y.mean()), 3) if len(y) else None,
        "roc_auc": round(float(roc_auc_score(y, scores[test])), 3) if both else None,
        "pr_auc": round(float(average_precision_score(y, scores[test])), 3) if both else None,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(2 * precision * recall / max(precision + recall, 1e-12), 3),
        "false_alarms_per_day": round(float((predicted & ~y).sum()) / test_days, 2),
        "threshold": threshold,
    }
    return row


def _warnings(
    data: PredictionSet,
    alarm: NDArray[np.bool_],
    test: NDArray[np.bool_],
    test_part: NDArray[np.bool_],
    horizon: timedelta,
) -> dict[str, Any]:
    """How many of the test period's new failures got a warning first, and how early."""
    leads = lead_times(data, alarm & test, horizon)
    in_test = test_part[np.flatnonzero(data.onset)]
    warned = [lead for lead, keep in zip(leads, in_test, strict=True) if keep and lead is not None]
    return {
        "new_failures": int(in_test.sum()),
        "warned": len(warned),
        "median_lead_minutes": (
            round(median(lead / timedelta(minutes=1) for lead in warned)) if warned else None
        ),
    }


def _best_threshold(y: NDArray[np.bool_], scores: NDArray[np.float64]) -> float:
    """The score cut-off with the best F1 on ``y`` (labels are fair game for a supervised
    model's threshold, as long as they are not the test labels)."""
    if not y.any():
        return float("inf")  # no failures to aim at: never warn
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def markdown(result: dict[str, Any]) -> str:
    def fmt(value: object) -> str:
        return "-" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = [
        "# Failure prediction on BGL",
        "",
        f"Generated by `scripts/prediction_study.py`. {result['lines']:,} lines, "
        f"{result['windows']:,} windows of {result['window_minutes']:g} minutes; the test set is "
        f"the last 40% ({result['test_days']:g} days). A window fails when it holds a line tagged "
        'as an alert. "New failure" only scores windows with no failure in the past '
        f"{result['lookback_minutes']:g} minutes.",
        "",
        "| Horizon | Question | Scorer | Test windows | Base rate | ROC-AUC | PR-AUC | Precision "
        "| Recall | F1 | False alarms/day |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        cells = [f"{r['horizon_hours']:g} h", r["question"], r["scorer"], r["test_windows"],
                 r["base_rate"], r["roc_auc"], r["pr_auc"], r["precision"], r["recall"], r["f1"],
                 r["false_alarms_per_day"]]  # fmt: skip
        lines.append("| " + " | ".join(fmt(c) for c in cells) + " |")
    lines += [
        "",
        'Warnings before new failures ("new failure" rows): how many of the test period\'s new '
        "failures had a warning within the horizon before them, how early, and at what cost in "
        "false alarms. A scorer that warns all the time warns before every failure.",
        "",
        "| Horizon | Scorer | New failures | Warned | Median lead (min) | False alarms/day |",
        "|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        if r["question"] == "new failure":
            cells = [f"{r['horizon_hours']:g} h", r["scorer"], r["new_failures"], r["warned"],
                     r["median_lead_minutes"], r["false_alarms_per_day"]]  # fmt: skip
            lines.append("| " + " | ".join(fmt(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    result = run(args.data_dir / DATASETS["bgl"].log, args.cache_dir)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "prediction.json").write_text(json.dumps(result, indent=2) + "\n")
    text = markdown(result)
    (args.results_dir / "prediction.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
