import importlib.util
import re
from pathlib import Path

DEMO = Path(__file__).parent.parent / "scripts" / "demo.py"


def test_demo_incident_reaches_high(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("demo", DEMO)
    assert spec is not None and spec.loader is not None
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)

    table = demo.run_demo(tmp_path, traffic=0.15)  # ~15% of the demo's traffic: a few seconds

    assert "\x1b[" not in table
    # The peak falls inside the incident (14:00-15:05) and reaches at least HIGH.
    assert re.search(r"Peak risk\s+\d+/100 (HIGH|CRITICAL)\s+2026-11-30 1[45]:", table), table
    assert "never seen in training" in table
    assert "Database timeouts" in table
    assert (tmp_path / "report.html").stat().st_size > 0
    assert "Peak&#160;risk" in (tmp_path / "analyze.svg").read_text(encoding="utf-8")  # SVG spaces
    assert (tmp_path / "analyze.txt").read_text(encoding="utf-8") == table
