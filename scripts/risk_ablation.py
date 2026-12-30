"""Risk-score ablation on BGL and HDFS: what does each of the six signals add?

    python scripts/risk_ablation.py [--data-dir data] [--cache-dir data/cache]

Writes results/ablation.json and results/ablation.md; docs/ablation-study.md discusses them.
On BGL a default model is trained on the first 60% of the lines and scores the rest, the way
``train`` and ``analyze`` do; a window counts as labelled when it holds a line the BGL admins
tagged as an alert. HDFS is scored by session, with the benchmark's split and block labels. Two
models are compared: one trained on everything, incidents included (an unlabelled production
log), and one trained on the unlabelled windows only (a healthy log).

Each signal's points are then left out in turn. Dropping points also lowers every total, so
F1 at the fixed MODERATE cut-off mixes "the signal was useful" with "the cut-off is now too
high". PR-AUC (no cut-off) and the best F1 over all cut-offs (picked with the test labels, so
reference only) separate the two. Intervals come from resampling whole days
(hours on HDFS), because neighbouring windows are not independent.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import precision_recall_fscore_support

from logpulse.analysis import Analyzer
from logpulse.config import Config
from logpulse.evaluate import DATASETS, TRAIN_SHARE, window_labels
from logpulse.parsing.formats import get_parser
from logpulse.parsing.reader import read_lines
from logpulse.parsing.templates import TemplateMiner
from logpulse.pipeline import mine_events, train
from logpulse.schema import ParseStats
from logpulse.windows import make_windows

SIGNALS = (
    "anomaly_score",
    "error_rate",
    "critical_events",
    "repeated_failures",
    "unseen_templates",
    "consecutive_anomalies",
)
DETECTOR = ("anomaly_score", "consecutive_anomalies")  # the two that need the ML detector
RESAMPLES = 1000
Array = NDArray[Any]


def collect(log: Path, config: Config) -> dict[str, Any]:
    """Points per signal, detector alarm and label for every analysed window."""
    with log.open("rb") as stream:
        n_lines = sum(1 for _ in stream)
    lines = iter(read_lines(log))
    parser = get_parser("bgl", config.parsing)

    def windows(source: Any, miner: TemplateMiner) -> Any:
        events = mine_events(
            source,
            parser,
            miner,
            ParseStats(),
            source=log.name,
            max_continuation=config.parsing.multiline_max_lines,
        )
        return make_windows(events, config.windows)

    miner = TemplateMiner(config.parsing)
    training = list(windows(islice(lines, int(n_lines * TRAIN_SHARE)), miner))
    clean = [w for w in training if not w.labelled]
    analyzers = {
        "everything": Analyzer(train(training, miner, config, "bgl", log.name)),
        "healthy": Analyzer(train(clean, miner, config, "bgl", log.name)),
    }
    shared = analyzers["everything"].miner  # one pass over the lines feeds both models
    analyzers["healthy"].miner = shared
    points: dict[str, list[list[float]]] = {name: [] for name in analyzers}
    alarms: dict[str, list[bool]] = {name: [] for name in analyzers}
    labels, groups = [], []
    for window in windows(lines, shared):
        labels.append(window.labelled > 0)
        groups.append(window.start.toordinal())  # whole days are resampled
        for name, analyzer in analyzers.items():
            report = analyzer.report(window)
            by_signal = {c.signal: c.points for c in report.risk.breakdown}
            points[name].append([by_signal[s] for s in SIGNALS])
            alarms[name].append(report.is_anomaly)
    return {
        "train_windows": {"everything": len(training), "healthy": len(clean)},
        "labels": np.array(labels),
        "groups": np.array(groups),
        "points": {k: np.array(v) for k, v in points.items()},
        "alarms": {k: np.array(v) for k, v in alarms.items()},
    }


def collect_hdfs(log: Path, labels: Path, config: Config) -> dict[str, Any]:
    """The same for HDFS sessions, split by session like ``logpulse benchmark``: cutting the
    lines would leave half-sessions at the cut, which look anomalous (DECISIONS #21)."""
    config = config.model_copy(update={"windows": DATASETS["hdfs"].windows})
    miner = TemplateMiner(config.parsing)
    events = mine_events(
        read_lines(log),
        get_parser("hdfs", config.parsing),
        miner,
        ParseStats(),
        source=log.name,
        max_continuation=config.parsing.multiline_max_lines,
    )
    sessions = list(make_windows(events, config.windows))
    anomalous = window_labels(sessions, labels)
    cut = int(len(sessions) * TRAIN_SHARE)
    training = sessions[:cut]
    clean = [w for w, bad in zip(training, anomalous[:cut], strict=True) if not bad]
    data: dict[str, Any] = {
        "train_windows": {"everything": len(training), "healthy": len(clean)},
        "labels": anomalous[cut:],
        # The test sessions start within about a day, so whole hours are resampled.
        "groups": np.array([int(w.start.timestamp() // 3600) if w.start else 0
                            for w in sessions[cut:]]),
        "points": {},
        "alarms": {},
    }  # fmt: skip
    for name, windows in (("everything", training), ("healthy", clean)):
        analyzer = Analyzer(train(windows, miner, config, "hdfs", log.name))
        reports = [analyzer.report(w) for w in sessions[cut:]]
        by_signal = [{c.signal: c.points for c in r.risk.breakdown} for r in reports]
        data["points"][name] = np.array([[b[s] for s in SIGNALS] for b in by_signal])
        data["alarms"][name] = np.array([r.is_anomaly for r in reports])
    return data


def total(points: Array, keep: list[int]) -> Array:
    """The integer score, rounded as ``risk.score_risk`` does, from the kept signals."""
    tenths = np.rint(10 * points[:, keep].sum(axis=1)).astype(int)
    return np.asarray(np.minimum(100, (tenths + 5) // 10))


def curves(positive: Array, negative: Array) -> tuple[Array, Array, Array]:
    """Precision, recall and F1 when flagging ``score >= c``, for c = 0..100 on the last axis,
    from counts of labelled and unlabelled windows per score."""
    hits = positive[..., ::-1].cumsum(axis=-1)[..., ::-1]
    flagged = hits + negative[..., ::-1].cumsum(axis=-1)[..., ::-1]
    labelled = hits[..., :1]
    precision = hits / np.maximum(flagged, 1)
    recall = hits / np.maximum(labelled, 1)
    return precision, recall, 2 * hits / np.maximum(flagged + labelled, 1)


def average_precision(positive: Array, negative: Array) -> Array:
    """PR-AUC from the same counts (equal to scikit-learn's average_precision_score)."""
    precision, _, _ = curves(positive, negative)
    return np.asarray((precision * positive).sum(-1) / np.maximum(positive.sum(-1), 1))


def ablate(data: dict[str, Any], model: str, moderate: int) -> list[dict[str, Any]]:
    y, points = data["labels"], data["points"][model]
    everything = list(range(len(SIGNALS)))
    detector = [SIGNALS.index(s) for s in DETECTOR]
    variants = {"all six signals": everything}
    variants |= {f"without {s}": [i for i in everything if i != j] for j, s in enumerate(SIGNALS)}
    variants["without the detector (both its signals)"] = [
        i for i in everything if i not in detector
    ]
    variants |= {f"only {s}": [j] for j, s in enumerate(SIGNALS)}

    group_ids, group = np.unique(data["groups"], return_inverse=True)
    n = len(group_ids)
    # How often each day (or hour) is drawn in each resample; the same draws for every variant.
    draws = np.random.default_rng(42).multinomial(n, [1 / n] * n, RESAMPLES)
    rows: list[dict[str, Any]] = []
    full: tuple[Array, Array] | None = None
    for name, keep in variants.items():
        score = total(points, keep)
        counts = np.zeros((2, n, 101), dtype=np.int64)  # windows per label, group and score
        np.add.at(counts, (y.astype(int), group, score), 1)
        negative, positive = counts.sum(axis=1)
        precision, recall, f1 = curves(positive, negative)
        boot_negative, boot_positive = (draws @ c for c in counts)
        boot_f1 = curves(boot_positive, boot_negative)[2][:, moderate]
        boot_ap = average_precision(boot_positive, boot_negative)
        full = full or (boot_f1, boot_ap)
        best = int(np.argmax(f1[1:])) + 1  # a cut-off of 0 would flag everything
        rows.append(
            {
                "variant": name,
                "precision": round(float(precision[moderate]), 3),
                "recall": round(float(recall[moderate]), 3),
                "f1": round(float(f1[moderate]), 3),
                "pr_auc": round(float(average_precision(positive, negative)), 3),
                "best_f1_oracle": round(float(f1[best]), 3),
                "best_cutoff": best,
                # paired differences to the full score, 95% interval
                "f1_change": _interval(boot_f1 - full[0]),
                "pr_auc_change": _interval(boot_ap - full[1]),
            }
        )
    return rows


def _interval(differences: Array) -> list[float]:
    return [round(float(q), 3) for q in np.quantile(differences, [0.025, 0.975])]


def markdown(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Risk-score ablation",
        "",
        "Generated by `scripts/risk_ablation.py`. P, R and F1 are for risk >= MODERATE. Best F1 "
        "picks its cut-off with the test labels: reference only. Changes are 95% intervals "
        f"against all six signals, from {RESAMPLES:,} resamples of whole days (BGL) or hours "
        "(HDFS).",
    ]
    for result in results:
        for model, part in result["models"].items():
            p, r, f1 = (part["detector_alarm"][k] for k in ("precision", "recall", "f1"))
            lines += [
                "",
                f"## {result['dataset'].upper()}, trained on {model}",
                "",
                f"{part['train_windows']:,} training windows; {result['windows']:,} test windows, "
                f"{result['labelled']:,} labelled. Detector alarm alone: P {p:.3f}, R {r:.3f}, "
                f"F1 {f1:.3f}.",
                "",
                "| Signals | P | R | F1 | F1 change | PR-AUC | PR-AUC change | Best F1 (cut-off) |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for i, row in enumerate(part["rows"]):
                change = [
                    "-" if i == 0 else "{:+.3f} to {:+.3f}".format(*row[k])
                    for k in ("f1_change", "pr_auc_change")
                ]
                lines.append(
                    f"| {row['variant']} | {row['precision']:.3f} | {row['recall']:.3f} "
                    f"| {row['f1']:.3f} | {change[0]} | {row['pr_auc']:.3f} | {change[1]} "
                    f"| {row['best_f1_oracle']:.3f} ({row['best_cutoff']}) |"
                )
    return "\n".join(lines) + "\n"


def run(log: Path, labels: Path | None = None, cache: Path | None = None) -> dict[str, Any]:
    """BGL (labels inside the log) or, with a block-label file, HDFS."""
    config = Config()
    if cache is not None and cache.exists():
        data = joblib.load(cache)
    else:
        data = collect_hdfs(log, labels, config) if labels else collect(log, config)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(data, cache, compress=3)
    moderate = config.risk.levels.moderate
    models = {}
    for name in data["points"]:
        alarm = precision_recall_fscore_support(
            data["labels"], data["alarms"][name], average="binary", zero_division=0
        )[:3]
        models[name] = {
            "train_windows": data["train_windows"][name],
            "detector_alarm": {
                k: round(float(v), 3)
                for k, v in zip(("precision", "recall", "f1"), alarm, strict=True)
            },
            "rows": ablate(data, name, moderate),
        }
    return {
        "dataset": "hdfs" if labels else "bgl",
        "windows": len(data["labels"]),
        "labelled": int(data["labels"].sum()),
        "moderate": moderate,
        "models": models,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    # The caches are not keyed: delete ablation-*.joblib after changing parsing or scoring.
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    results = []
    for name in ("bgl", "hdfs"):
        spec = DATASETS[name]
        labels = args.data_dir / spec.labels if spec.labels else None
        cache = args.cache_dir / f"ablation-{name}.joblib"
        results.append(run(args.data_dir / spec.log, labels, cache))
    output = {"created": datetime.now().replace(microsecond=0).isoformat(), "results": results}
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "ablation.json").write_text(json.dumps(output, indent=2) + "\n")
    text = markdown(results)
    (args.results_dir / "ablation.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
