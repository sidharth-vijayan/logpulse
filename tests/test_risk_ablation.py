"""scripts/risk_ablation.py: the ablation arithmetic, and a run on the BGL sample."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import risk_ablation


def test_metrics_match_scikit_learn() -> None:
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.2
    score = np.clip(rng.integers(0, 60, 500) + 25 * y, 0, 100)
    positive = np.bincount(score[y], minlength=101)
    negative = np.bincount(score[~y], minlength=101)
    ap = risk_ablation.average_precision(positive, negative)
    assert ap == pytest.approx(average_precision_score(y, score))
    f1 = risk_ablation.curves(positive, negative)[2]
    assert f1[30] == pytest.approx(f1_score(y, score >= 30))


def test_total_rounds_like_the_risk_score() -> None:
    points = np.array([[20.0, 9.5, 0, 0, 0, 0], [20.0, 9.4, 0, 0, 0, 0]])
    assert risk_ablation.total(points, [0, 1]).tolist() == [30, 29]  # half up
    assert risk_ablation.total(points, [1]).tolist() == [10, 9]


def test_removing_the_only_useful_signal_hurts() -> None:
    y = np.arange(200) % 4 == 0
    points = np.zeros((200, 6))
    points[y, 1] = 40.0  # only error_rate tracks the label
    data = {"labels": y, "groups": np.arange(200) // 20, "points": {"m": points}}
    rows = {r["variant"]: r for r in risk_ablation.ablate(data, "m", 30)}
    assert rows["all six signals"]["f1"] == 1.0
    assert rows["without error_rate"]["f1"] == 0.0
    assert rows["without error_rate"]["pr_auc"] == pytest.approx(0.25)  # the base rate
    assert rows["without anomaly_score"]["f1_change"] == [0.0, 0.0]


DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize(
    ("log", "labels"),
    [("bgl_sample.log", None), ("hdfs_sample.log", DATA / "hdfs_sample_labels.csv")],
)
def test_runs_on_the_samples(log: str, labels: Path | None) -> None:
    result = risk_ablation.run(DATA / log, labels)
    assert set(result["models"]) == {"everything", "healthy"}
    assert "without the detector" in risk_ablation.markdown([result])
