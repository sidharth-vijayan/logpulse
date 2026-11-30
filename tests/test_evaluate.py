import json
from pathlib import Path

from logpulse.config import Config
from logpulse.detectors import DETECTORS
from logpulse.evaluate import DATASETS, load_windows, run_benchmark, save_results, window_labels

DATA = Path(__file__).parent / "data"
HDFS = (DATA / "hdfs_sample.log", DATA / "hdfs_sample_labels.csv")


def test_hdfs_sample_benchmark_and_cache(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    first = run_benchmark("hdfs", *HDFS, Config(), cache_dir=cache)
    assert first.parse_seconds is not None
    assert (first.lines, first.test_windows) == (4026, 40)
    assert [m.detector for m in first.metrics] == list(DETECTORS)
    for m in first.metrics:
        assert 0 <= m.precision <= 1
        assert 0 <= m.recall <= 1
        assert m.roc_auc is not None
        assert m.latency_ms_p50 < 50  # the per-window target

    second = run_benchmark("hdfs", *HDFS, Config(), detectors=["zscore"], cache_dir=cache)
    assert second.parse_seconds is None  # windows came from the cache
    assert second.metrics[0].f1 == first.metrics[0].f1


def test_save_results_merges_datasets(tmp_path: Path) -> None:
    result = run_benchmark("hdfs", *HDFS, Config(), detectors=["zscore"])
    save_results(result, tmp_path)
    save_results(result.model_copy(update={"dataset": "bgl"}), tmp_path)
    assert set(json.loads((tmp_path / "benchmarks.json").read_text())) == {"hdfs", "bgl"}
    markdown = (tmp_path / "benchmarks.md").read_text()
    assert "## HDFS:" in markdown
    assert "## BGL:" in markdown
    assert "| zscore |" in markdown


def test_bgl_windows_are_labelled_from_the_log_itself() -> None:
    windows, stats, _, _ = load_windows(DATA / "bgl_sample.log", DATASETS["bgl"], Config(), None)
    labels = window_labels(windows, None)
    assert stats.lines == 2000
    assert labels.any()
    assert not labels.all()
    assert all(w.notable == [] for w in windows)  # dropped: the benchmark explains nothing
