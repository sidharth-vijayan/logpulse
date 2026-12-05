import re
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from logpulse.report import MAX_BARS, ReportFormat, render_report, write_report
from logpulse.schema import (
    AnalysisResult,
    Explanation,
    Level,
    ParseStats,
    RelatedEvent,
    RiskLevel,
    RiskScore,
    SignalContribution,
    TemplateDeviation,
    WindowReport,
)

T0 = datetime(2026, 11, 30, 10, 0)
XSS = "<script>alert(1)</script>"

EXPLANATION = Explanation(
    top_templates=[
        TemplateDeviation(
            template_id=7, template="Query to <IP> timed out | retry <*>", count=42, expected=0.5
        ),
        TemplateDeviation(
            template_id=9,
            template="Disk quota exceeded on <PATH>",
            count=3,
            expected=0.0,
            unseen=True,
        ),
    ],
    related_events=[
        RelatedEvent(
            timestamp=T0 + timedelta(minutes=9),
            level=Level.ERROR,
            service="db-pool",
            message=f"query failed {XSS}",
            line_no=812,
            when="before",
        )
    ],
    co_occurring=["Retrying request <*>"],
    services={"db-pool": 30, "api": 12},
    recommendations=["Database timeouts: check database health and the connection-pool size."],
)


def window(
    i: int, score: int, level: RiskLevel, explanation: Explanation | None = None
) -> WindowReport:
    start = T0 + timedelta(minutes=5 * i)
    return WindowReport(
        key=start.isoformat(sep=" "),
        start=start,
        end=start + timedelta(minutes=5),
        total=100 + i,
        errors=score // 2,
        warnings=3,
        anomaly_score=score / 100,
        is_anomaly=score >= 60,
        risk=RiskScore(
            score=score,
            level=level,
            breakdown=[
                SignalContribution(
                    signal="anomaly_score",
                    points=score * 35 / 100,
                    max_points=35,
                    detail="score 0.85 vs threshold 0.62",
                ),
                SignalContribution(
                    signal="error_rate",
                    points=12.5,
                    max_points=20,
                    detail="error rate 42% vs 3% in training",
                ),
            ],
        ),
        explanation=explanation,
    )


def make_result(windows: list[WindowReport]) -> AnalysisResult:
    return AnalysisResult(
        source="app.log",
        format="python",
        detector="iforest",
        threshold=0.62,
        windowing="sliding windows of 300 s every 60 s",
        analyzed_at=datetime(2026, 12, 1, 9, 30),
        parse=ParseStats(lines=12_345, events=12_300, malformed=45),
        windows=windows,
    )


RESULT = make_result(
    [
        window(0, 5, RiskLevel.LOW),
        window(1, 35, RiskLevel.MODERATE),
        window(2, 85, RiskLevel.CRITICAL, EXPLANATION),
    ]
)


@pytest.mark.parametrize("fmt", ["html", "md"])
def test_report_shows_summary_health_and_explanation(fmt: ReportFormat) -> None:
    text = render_report(RESULT, fmt)
    for expected in [
        "app.log",
        "iforest",
        "12,345 lines, 12,300 events, 45 malformed",
        "3 analysed, 1 flagged anomalous",
        "CRITICAL 85",
        "2026-11-30 10:10:00 to 10:15:00",  # the peak window
        *RiskLevel,
        "12.5 / 20",
        "Disk quota exceeded",
        "unseen in training",
        "db-pool",
        "connection-pool size",
        "potential contributing factors",
        "it does not predict failures",
    ]:
        assert expected in text, expected


def test_html_escapes_log_text_and_is_self_contained() -> None:
    html = render_report(RESULT, "html")
    assert XSS not in html
    assert "query failed &lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script" not in html
    assert "http://" not in html
    assert "https://" not in html
    assert html.count("<svg") == 2


def test_markdown_puts_log_text_in_code_spans_and_escapes_pipes() -> None:
    md = render_report(RESULT, "md")
    assert r"| `Query to <IP> timed out \| retry <*>` | 42 | 0.5 |" in md
    assert f"| `query failed {XSS}` |" in md
    assert "<svg" not in md


def test_json_round_trips() -> None:
    assert AnalysisResult.model_validate_json(render_report(RESULT, "json")) == RESULT


@pytest.mark.parametrize(
    ("name", "start"),
    [("r.html", "<!doctype html>"), ("r.MD", "# LogPulse report"), ("r.json", "{")],
)
def test_write_report_picks_the_format_from_the_suffix(
    tmp_path: Path, name: str, start: str
) -> None:
    write_report(RESULT, tmp_path / name)
    assert (tmp_path / name).read_text(encoding="utf-8").startswith(start)


def test_write_report_rejects_other_suffixes(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\.html, \.md or \.json"):
        write_report(RESULT, tmp_path / "report.txt")
    assert not (tmp_path / "report.txt").exists()


@pytest.mark.parametrize("fmt", ["html", "md", "json"])
def test_zero_windows_render(fmt: ReportFormat) -> None:
    text = render_report(make_result([]), fmt)
    assert "app.log" in text
    assert "<svg" not in text


@pytest.mark.parametrize("n", [1, 10_000])
def test_risk_chart_draws_at_most_max_bars(n: int) -> None:
    html = render_report(make_result([window(i, i % 100, RiskLevel.LOW) for i in range(n)]), "html")
    bars = re.findall(r'<rect class="(?:LOW|MODERATE|HIGH|CRITICAL)"', html)
    assert 0 < len(bars) <= min(n, MAX_BARS)


def test_riskiest_lists_distinct_stretches_for_sliding_windows() -> None:
    # Five-minute windows starting every minute: one incident shows up in neighbouring windows.
    def at(minute: int, score: int) -> WindowReport:
        w = window(0, score, RiskLevel.HIGH)
        start = T0 + timedelta(minutes=minute)
        return w.model_copy(update={"start": start, "end": start + timedelta(minutes=5)})

    windows = [at(0, 70), at(1, 90), at(2, 80), at(3, 60), at(20, 75), at(21, 65)]
    result = make_result(windows)
    assert [w.risk.score for w in result.riskiest(3)] == [90, 75]
    fixed = result.model_copy(update={"windowing": "fixed 300 s windows"})
    assert [w.risk.score for w in fixed.riskiest(3)] == [90, 80, 75]
