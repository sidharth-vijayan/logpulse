import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_quality import compare  # noqa: E402

BASELINE = json.loads((ROOT / "results" / "ci-baseline.json").read_text(encoding="utf-8"))


def test_the_baseline_passes_against_itself() -> None:
    assert compare(BASELINE, BASELINE) == []


def test_a_drop_in_any_detector_metric_is_reported() -> None:
    fresh = json.loads(json.dumps(BASELINE))
    iforest = next(m for m in fresh["hdfs"]["metrics"] if m["detector"] == "iforest")
    iforest["recall"] -= 0.059  # one missed session
    del fresh["hdfs"]["metrics"][0]  # zscore
    assert compare(fresh, BASELINE) == [
        "hdfs/zscore: missing from the fresh results",
        "hdfs/iforest recall: 0.765 -> 0.706",
    ]
