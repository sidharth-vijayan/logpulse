from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path

import pytest
from conftest import AppLog
from typer.testing import CliRunner

from logpulse.cli import app
from logpulse.schema import AnalysisResult

runner = CliRunner(env={"COLUMNS": "200"})  # wide output: no wrapping in assertions
DATA = Path(__file__).parent / "data"

CUSTOM_CONFIG = r"""
parsing:
  custom_formats:
    - name: myapp
      pattern: '^(?P<timestamp>\S+ \S+) \[(?P<level>\w+)\] (?P<message>.*)$'
      timestamp_format: '%Y-%m-%d %H:%M:%S'
"""


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output == f"logpulse {version('logpulse')}\n"


def test_parse_detects_and_summarises_a_loghub_sample() -> None:
    result = runner.invoke(app, ["parse", str(DATA / "hdfs_sample.log"), "-n", "3"])
    assert result.exit_code == 0, result.output
    assert "hdfs (auto-detected: parses 100% of sampled lines)" in result.output
    assert "Sample events" in result.output
    assert "Receiving block <BLK> src: /<IP> dest: /<IP>" in result.output
    assert "malformed lines skipped" not in result.output


def test_parse_with_the_wrong_format_reports_malformed_lines_and_still_exits_0() -> None:
    result = runner.invoke(app, ["parse", str(DATA / "bgl_sample.log"), "--format", "json"])
    assert result.exit_code == 0, result.output
    assert "malformed lines skipped (first 5 shown)" in result.output
    assert "no events parsed" in result.output


def test_parse_uses_custom_formats_from_config(tmp_path: Path) -> None:
    log = tmp_path / "app.log"
    log.write_text("2026-11-30 10:00:00 [ERROR] boom\n2026-11-30 10:00:01 [INFO] ok\n")
    config = tmp_path / "config.yaml"
    config.write_text(CUSTOM_CONFIG)
    result = runner.invoke(app, ["parse", str(log), "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert "myapp (auto-detected" in result.output


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--format", "nope"], "unknown format 'nope'"),
        (["--config", "{bad_config}"], "Extra inputs are not permitted"),
        (["--file", "{prose}"], "pass --format"),
    ],
)
def test_parse_errors_exit_2(tmp_path: Path, args: list[str], expected: str) -> None:
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text("parsing:\n  typo: 1\n")
    prose = tmp_path / "prose.txt"
    prose.write_text("Once upon a time\nthere was a log file\n")
    target = str(DATA / "hdfs_sample.log")
    if args[0] == "--file":
        target, args = str(prose), []
    args = [a.format(bad_config=bad_config) for a in args]
    result = runner.invoke(app, ["parse", target, *args])
    assert result.exit_code == 2
    assert expected in result.output


def test_missing_file_is_a_usage_error() -> None:
    result = runner.invoke(app, ["parse", "does-not-exist.log"])
    assert result.exit_code == 2


def test_train_saves_a_model(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("windows:\n  mode: session\n")
    out = tmp_path / "model.joblib"
    args = ["train", str(DATA / "hdfs_sample.log"), "-c", str(config), "-m", "pca", "-o", str(out)]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert out.is_file()
    assert "Model trained" in result.output
    assert "pca, alarm threshold" in result.output


def test_train_errors_exit_2(tmp_path: Path) -> None:
    result = runner.invoke(app, ["train", str(DATA / "hdfs_sample.log"), "-m", "lstm"])
    assert result.exit_code == 2
    assert "unknown model 'lstm'" in result.output

    tiny = tmp_path / "tiny.log"
    tiny.write_text("081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_1\n")
    result = runner.invoke(app, ["train", str(tiny), "-o", str(tmp_path / "m.joblib")])
    assert result.exit_code == 2
    assert "need at least 10 windows" in result.output


def test_benchmark_on_the_hdfs_sample(tmp_path: Path) -> None:
    args = [
        "benchmark",
        "-d",
        "hdfs",
        "--log",
        str(DATA / "hdfs_sample.log"),
        "--labels",
        str(DATA / "hdfs_sample_labels.csv"),
        "--results-dir",
        str(tmp_path),
        "--no-cache",
        "-m",
        "zscore,pca",
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "HDFS: sessions keyed by" in result.output
    assert "zscore" in result.output
    assert "pca" in result.output
    assert (tmp_path / "benchmarks.json").is_file()
    assert (tmp_path / "benchmarks.md").is_file()


def test_benchmark_track_logs_one_mlflow_run_per_detector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mlflow = pytest.importorskip("mlflow")  # optional: pip install mlflow
    monkeypatch.chdir(tmp_path)  # the store and its artifacts land here, not in the repo
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    log, labels = DATA / "hdfs_sample.log", DATA / "hdfs_sample_labels.csv"
    args = ["benchmark", "-d", "hdfs", "--log", str(log), "--labels", str(labels)]
    args += ["--results-dir", str(tmp_path), "--no-cache", "-m", "zscore,pca", "--track"]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "Logged 2 MLflow runs" in result.output
    runs = mlflow.search_runs(experiment_names=["logpulse-benchmarks"], output_format="list")
    assert sorted(r.data.params["detector"] for r in runs) == ["pca", "zscore"]
    assert all("f1" in r.data.metrics and "sha256.labels" in r.data.params for r in runs)


def test_train_writes_a_model_card(tmp_path: Path) -> None:
    out = tmp_path / "m.joblib"
    result = runner.invoke(app, ["train", str(DATA / "bgl_sample.log"), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert "model card: m.json" in result.output
    assert (tmp_path / "m.json").is_file()


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["-d", "nope"], "unknown dataset 'nope'"),
        (["-d", "hdfs", "-m", "lstm"], "unknown detector"),
        (["-d", "hdfs", "--log", str(DATA / "hdfs_sample.log")], "needs block labels"),
        (["-d", "bgl", "--data-dir", "no-such-dir"], "not found"),
    ],
)
def test_benchmark_input_errors_exit_2(args: list[str], expected: str) -> None:
    result = runner.invoke(app, ["benchmark", *args])
    assert result.exit_code == 2
    assert expected in result.output


@pytest.fixture
def minute_model(tmp_path: Path, app_log: AppLog) -> Path:
    """A model trained on two healthy hours, one-minute windows."""
    config = tmp_path / "minutes.yaml"
    config.write_text("windows:\n  mode: fixed\n  size_seconds: 60\n")
    model = tmp_path / "model.joblib"
    healthy = app_log(tmp_path / "healthy.log", minutes=120, seed=1)
    result = runner.invoke(app, ["train", str(healthy), "-c", str(config), "-o", str(model)])
    assert result.exit_code == 0, result.output
    return model


def test_analyze_table_json_and_fail_on(
    tmp_path: Path, app_log: AppLog, minute_model: Path
) -> None:
    log = app_log(tmp_path / "incident.log", minutes=60, seed=2, incident=range(30, 33))
    base = ["analyze", str(log), "--model-path", str(minute_model)]

    table = runner.invoke(app, base)
    assert table.exit_code == 0, table.output
    assert "Riskiest windows" in table.output
    assert "Database timeouts" in table.output
    assert "not root causes" in table.output

    as_json = runner.invoke(app, [*base, "--output", "json"])
    assert as_json.exit_code == 0, as_json.output
    result = AnalysisResult.model_validate_json(as_json.stdout)
    assert max(w.risk.score for w in result.windows) >= 80

    assert runner.invoke(app, [*base, "--fail-on", "critical"]).exit_code == 1
    healthy = app_log(tmp_path / "calm.log", minutes=30, seed=5)
    calm = runner.invoke(
        app, ["analyze", str(healthy), "-m", str(minute_model), "--fail-on", "critical"]
    )
    assert calm.exit_code == 0, calm.output


def test_analyze_input_errors(tmp_path: Path, minute_model: Path) -> None:
    log = DATA / "hdfs_sample.log"
    bad_output = runner.invoke(app, ["analyze", str(log), "-m", str(minute_model), "-o", "xml"])
    assert bad_output.exit_code == 2
    bad_level = runner.invoke(app, ["analyze", str(log), "-m", str(minute_model), "--fail-on", "x"])
    assert bad_level.exit_code == 2
    not_a_model = tmp_path / "junk.joblib"
    not_a_model.write_bytes(b"not a pickle")
    junk = runner.invoke(app, ["analyze", str(log), "-m", str(not_a_model)])
    assert junk.exit_code == 2
    assert "cannot load model" in junk.output


@pytest.mark.parametrize("suffix", [".html", ".md", ".json"])
def test_report_writes_each_format(
    tmp_path: Path, app_log: AppLog, minute_model: Path, suffix: str
) -> None:
    log = app_log(tmp_path / "incident.log", minutes=45, seed=2, incident=range(30, 33))
    out = tmp_path / f"report{suffix}"
    result = runner.invoke(app, ["report", str(log), "-m", str(minute_model), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert "Report written" in result.output
    text = out.read_text(encoding="utf-8")
    assert "CRITICAL" in text
    if suffix == ".html":
        assert "<svg" in text


def test_watch_alerts_with_cooldown(
    tmp_path: Path, app_log: AppLog, minute_model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = app_log(tmp_path / "live.log", minutes=45, seed=2, incident=range(30, 33))

    def finite_follow(path: Path, **_: object) -> Iterator[str]:
        yield from path.read_text(encoding="utf-8").splitlines()

    monkeypatch.setattr("logpulse.watch.follow", finite_follow)
    result = runner.invoke(app, ["watch", str(log), "-m", str(minute_model)])
    assert result.exit_code == 0, result.output
    assert "Watching" in result.output
    assert "45 windows scored" in result.output
    # HIGH, then a repeat (held back by the cooldown), then an escalation to CRITICAL
    assert "2 alerts" in result.output
    assert "Database timeouts" in result.output


def test_watch_needs_an_idle_timeout_for_session_models(tmp_path: Path) -> None:
    config = tmp_path / "sessions.yaml"
    config.write_text("windows:\n  mode: session\n")
    model = tmp_path / "sessions.joblib"
    trained = runner.invoke(
        app, ["train", str(DATA / "hdfs_sample.log"), "-c", str(config), "-o", str(model)]
    )
    assert trained.exit_code == 0, trained.output
    result = runner.invoke(app, ["watch", str(tmp_path / "x.log"), "-m", str(model)])
    assert result.exit_code == 2
    assert "session_idle_seconds" in result.output


@pytest.mark.parametrize("command", ["analyze", "report", "watch"])
def test_model_path_is_required(tmp_path: Path, command: str) -> None:
    # Models are pickles: never load one implicitly from the current directory.
    log = tmp_path / "x.log"
    log.write_text("hello\n", encoding="utf-8")
    result = runner.invoke(app, [command, str(log)])
    assert result.exit_code == 2
    assert "Missing option" in result.output


def test_log_text_is_never_read_as_markup(tmp_path: Path) -> None:
    # The session key ends up in titles; Rich used to read "[a-f0-9-]" as a style tag.
    config = tmp_path / "sessions.yaml"
    config.write_text("windows:\n  mode: session\n  session_key: 'blk_[a-f0-9-]+'\n")
    model = tmp_path / "sessions.joblib"
    log = str(DATA / "hdfs_sample.log")
    trained = runner.invoke(app, ["train", log, "-c", str(config), "-o", str(model)])
    assert trained.exit_code == 0, trained.output
    result = runner.invoke(app, ["analyze", log, "-m", str(model)])
    assert result.exit_code == 0, result.output
    assert "sessions keyed by blk_[a-f0-9-]+" in result.output
    window = runner.invoke(app, ["analyze", log, "-m", str(model), "--window", "60"])
    assert window.exit_code == 2
    assert "sessions" in window.output


def test_bad_options_and_outputs_exit_2_before_analysing(
    tmp_path: Path, minute_model: Path
) -> None:
    log = str(DATA / "hdfs_sample.log")
    base = ["analyze", log, "-m", str(minute_model)]
    assert "finite" in runner.invoke(app, [*base, "--threshold", "nan"]).output
    assert runner.invoke(app, [*base, "--fail-on", "low"]).exit_code == 2
    missing = tmp_path / "nodir" / "r.html"
    report = runner.invoke(app, ["report", log, "-m", str(minute_model), "-o", str(missing)])
    assert report.exit_code == 2
    assert "does not exist" in report.output
    train = runner.invoke(app, ["train", log, "-o", str(tmp_path)])
    assert train.exit_code == 2
    assert "is a directory" in train.output


def test_a_log_without_timestamps_is_an_error_not_a_clean_result(
    tmp_path: Path, minute_model: Path
) -> None:
    log = tmp_path / "no_time.jsonl"
    log.write_text('{"level": "fatal", "msg": "kernel panic"}\n' * 20)
    result = runner.invoke(app, ["analyze", str(log), "-m", str(minute_model), "-f", "json"])
    assert result.exit_code == 2
    assert "timestamps" in result.output
