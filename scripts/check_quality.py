"""CI quality gate: fail if a benchmark's detection metrics dropped below the baseline.

    python scripts/check_quality.py FRESH.json results/ci-baseline.json

Both files are ``logpulse benchmark`` outputs. CI benchmarks the committed HDFS sample
(100 blocks, deterministic), so this catches changes that quietly break detection; with
40 test sessions it is a regression alarm, not a measure of real-world accuracy. After a
deliberate change in results, refresh the baseline by copying the fresh file over it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

GATED = ("precision", "recall", "f1", "roc_auc", "pr_auc")
TOLERANCE = 0.01  # float noise across platforms; one missed HDFS-sample session costs 0.059


def compare(fresh: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Every gated metric that fell more than TOLERANCE below the baseline, as messages."""
    drops = []
    for dataset, base in baseline.items():
        got = {m["detector"]: m for m in fresh.get(dataset, {}).get("metrics", [])}
        for want in base["metrics"]:
            name = f"{dataset}/{want['detector']}"
            have = got.get(want["detector"])
            if have is None:
                drops.append(f"{name}: missing from the fresh results")
                continue
            for metric in GATED:
                old, new = want[metric], have[metric]
                if old is not None and (new is None or new < old - TOLERANCE):
                    shown = "none" if new is None else f"{new:.3f}"
                    drops.append(f"{name} {metric}: {old:.3f} -> {shown}")
    return drops


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("fresh", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    fresh, baseline = (
        json.loads(p.read_text(encoding="utf-8")) for p in (args.fresh, args.baseline)
    )
    drops = compare(fresh, baseline)
    for line in drops:
        print(f"REGRESSION {line}")
    if not drops:
        print(f"OK: no gated metric ({', '.join(GATED)}) fell below {args.baseline}")
    return 1 if drops else 0


if __name__ == "__main__":
    sys.exit(main())
