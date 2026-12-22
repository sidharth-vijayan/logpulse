"""The study pipeline end to end, on a synthetic BGL log where failures *are* predictable.

Each failure is announced 20-40 minutes ahead by a warning that otherwise never appears. If
the pipeline is sound, the model finds it and warns before most failures; so a near-chance
result on the real BGL log reflects the data, not a bug in the pipeline.
"""

import importlib.util
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

STUDY = Path(__file__).parent.parent / "scripts" / "prediction_study.py"
T0 = datetime(2005, 6, 3, tzinfo=UTC)
NOISE = (
    ("KERNEL", "INFO", "instruction cache parity error corrected"),
    ("KERNEL", "INFO", "generating core.{n}"),
    ("APP", "INFO", "ciod: Received signal {n}"),
    ("MMCS", "INFO", "idoproxydb hit ASSERT condition: count={n}"),
)
PRECURSOR = ("KERNEL", "WARNING", "ddr: excessive soft failures, consider replacing the card")
FAILURE = ("KERNEL", "FATAL", "data storage interrupt")


def bgl_line(when: datetime, entry: tuple[str, str, str], tag: str = "-", n: int = 0) -> str:
    node = "R02-M1-N0-C:J12-U11"
    component, level, message = entry
    stamp = f"{when:%Y-%m-%d-%H.%M.%S}.{when.microsecond:06d}"
    return (
        f"{tag} {int(when.timestamp())} {when:%Y.%m.%d} {node} {stamp} {node} RAS {component} "
        f"{level} {message.format(n=n)}\n"
    )


def synthetic_log(path: Path, days: int = 6) -> int:
    rng = random.Random(7)
    failures, t = [], T0 + timedelta(hours=3)
    while t < T0 + timedelta(days=days):
        failures.append(t)
        t += timedelta(minutes=rng.randint(180, 300))
    events = [
        (T0 + timedelta(minutes=m, seconds=rng.randint(0, 59)), rng.choice(NOISE), "-")
        for m in range(days * 1440)
        for _ in range(2)
    ]
    for f in failures:
        events += [(f - timedelta(minutes=rng.randint(20, 40)), PRECURSOR, "-") for _ in range(3)]
        events += [(f + timedelta(seconds=s), FAILURE, "KERNDTLB") for s in range(0, 300, 20)]
    events.sort(key=lambda e: e[0])
    with path.open("w", encoding="utf-8") as out:
        for i, (when, entry, tag) in enumerate(events):
            out.write(bgl_line(when, entry, tag, n=i % 97))
    return len(failures)


def test_the_study_finds_a_planted_warning_sign(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("prediction_study", STUDY)
    assert spec is not None and spec.loader is not None
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    log = tmp_path / "BGL.log"
    synthetic_log(log)

    result = study.run(log, None, horizons=(timedelta(hours=1),))

    rows = {(r["question"], r["scorer"]): r for r in result["rows"]}
    model = rows["new failure", "gradient boosting"]
    # Warnings before (nearly) every failure, rarely otherwise. Windows 40-60 minutes before a
    # failure fall in its 1-hour horizon but precede the warning sign: no model can see those.
    assert model["warned"] >= 0.8 * model["new_failures"] > 0
    assert model["false_alarms_per_day"] < 1 and model["precision"] > 0.9
    assert 10 <= model["median_lead_minutes"] <= 40  # the sign comes 20-40 minutes ahead
    assert model["pr_auc"] > rows["new failure", "LogPulse anomaly score"]["pr_auc"]
    assert "failing now" in {scorer for _, scorer in rows}
    assert "| 1 h | new failure | gradient boosting |" in study.markdown(result)
