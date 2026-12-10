"""Experiment tracking: log each benchmark run to MLflow (optional, installed separately).

One MLflow run per detector, so runs compare side by side in the MLflow UI. MLflow picks
its store from ``MLFLOW_TRACKING_URI`` (default: ``mlflow.db`` in the working directory),
so nothing here needs a server.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from logpulse.config import Config
from logpulse.evaluate import BenchmarkResult
from logpulse.pipeline import git_commit

EXPERIMENT = "logpulse-benchmarks"
METRICS = ("precision", "recall", "f1", "roc_auc", "pr_auc", "best_f1_oracle", "fit_seconds")
METRICS_MS = ("latency_ms_p50", "latency_ms_p95")


def log_benchmark(
    result: BenchmarkResult, config: Config, data: dict[str, str], results_dir: Path
) -> list[str]:
    """Log ``result`` as one MLflow run per detector; returns the run ids.

    ``data`` names the input files' sha256 hashes, so a run says exactly what it measured.
    Raises ImportError when MLflow is not installed.
    """
    import mlflow

    mlflow.set_experiment(EXPERIMENT)
    params: dict[str, Any] = {
        "dataset": result.dataset,
        "windowing": result.windowing,
        "lines": result.lines,
        "templates": result.templates,
        "train_windows": result.train_windows,
        "test_windows": result.test_windows,
        "test_anomaly_rate": round(result.test_anomaly_rate, 6),
        "threshold_quantile": config.model.threshold_quantile,
        "threshold_mads": config.model.threshold_mads,
        **{f"sha256.{name}": digest for name, digest in data.items()},
        **{f"env.{k}": v for k, v in result.environment.items()},
    }
    tags = {"git_commit": git_commit() or "unknown"}
    run_ids = []
    for m in result.metrics:
        with mlflow.start_run(run_name=f"{result.dataset}-{m.detector}", tags=tags) as run:
            mlflow.log_params({**params, "detector": m.detector, "threshold": m.threshold})
            values = {k: getattr(m, k) for k in (*METRICS, *METRICS_MS)}
            mlflow.log_metrics({k: v for k, v in values.items() if v is not None})
            mlflow.log_dict(config.model_dump(mode="json"), "config.json")
            for name in ("benchmarks.json", "benchmarks.md"):
                mlflow.log_artifact(str(results_dir / name))
            run_ids.append(run.info.run_id)
    return run_ids
