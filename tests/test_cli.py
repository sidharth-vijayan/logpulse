from pathlib import Path

import pytest
from typer.testing import CliRunner

from logpulse.cli import app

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
    assert "logpulse 0.1.0" in result.output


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
