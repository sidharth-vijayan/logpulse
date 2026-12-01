import random
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import pytest

T0 = datetime(2026, 12, 1, 10, 0)

AppLog = Callable[..., Path]


def write_app_log(path: Path, minutes: int, seed: int, incident: range = range(0)) -> Path:
    """A synthetic service log in the python format, with realistic minute-to-minute variation
    (a perfectly regular log gives detectors zero variance to learn from). `incident` minutes
    add DB timeouts (every other request) and failed requests (every fourth)."""
    rng = random.Random(seed)
    lines = []
    for minute in range(minutes):
        requests = rng.randint(15, 25)
        for i in range(requests):
            ts = T0 + timedelta(minutes=minute, seconds=i * 60 // requests)
            stamp = f"{ts:%Y-%m-%d %H:%M:%S},{rng.randint(0, 999):03d}"
            lines.append(
                f"{stamp} - app.api - INFO - GET /orders/{rng.randint(1, 999)} 200 in {rng.randint(5, 50)} ms"
            )
            if rng.random() < 0.25:
                lines.append(f"{stamp} - app.db - INFO - query ok rows={rng.randint(1, 100)}")
            if rng.random() < 0.03:
                lines.append(
                    f"{stamp} - app.db - WARNING - slow query took {rng.randint(500, 2000)} ms"
                )
            if minute in incident and i % 2 == 0:
                lines.append(f"{stamp} - app.db - ERROR - DB connection pool timed out after 30 s")
            if minute in incident and i % 4 == 0:
                lines.append(f"{stamp} - app.api - ERROR - request failed: upstream timed out")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def app_log() -> AppLog:
    return write_app_log
