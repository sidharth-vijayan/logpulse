# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [SemVer](https://semver.org/).

## [Unreleased]

### Added
- Risk-score ablation on BGL and HDFS (`scripts/risk_ablation.py`, results in `results/ablation.md`, discussion in `docs/ablation-study.md`). The rules carry the score on BGL and the detector carries it on HDFS. No defaults changed.

## [0.3.0] - 2026-12-23

### Added
- Failure-prediction study on BGL: `prediction.GradientBoostingPredictor` implements the `FailurePredictor` interface, and `scripts/prediction_study.py` compares it with simple rules (results in `results/prediction.md`, discussion in `docs/prediction-study.md`). It predicts no better than chance there, so it is not used by any command.

### Changed
- README rewritten: shorter, plainer, organised around what the tool does and how to use it; implementation detail moved to docs/DECISIONS.md.

## [0.2.1] - 2026-12-12

### Added
- README screenshots: the demo's `analyze` output (an SVG that `scripts/demo.py` now writes) and the HTML report.
- README "Future work" section.

## [0.2.0] - 2026-12-11

### Added
- Model cards: `train` writes `model.json` beside the model, with the model's and the training log's sha256, the version, the git commit and the config.
- `benchmark --track` logs one MLflow run per detector (metrics, config, data hashes, git commit). MLflow is optional and installed separately (`pip install mlflow`): drain3 pins an old cachetools that MLflow can't use, so it can't be a declared extra.
- CI model quality gate: benchmarks the HDFS sample and fails if any detector's metrics fall below `results/ci-baseline.json` (`scripts/check_quality.py`).
- `windows.session_idle_seconds`: closes a session after a quiet spell, which bounds memory and lets `watch` score session models live.

### Fixed
- `watch` no longer loses lines a log got between its last poll and a rotation: the renamed file is found by its identity and read to its end first.
- `watch` notices a file truncated and regrown past the read position within one poll, by comparing the file's first 1 KB.
- `watch`'s alert cooldown table no longer grows forever with never-repeating keys (HDFS block ids): expired keys are pruned.

## [0.1.0] - 2026-12-07

First release.

### Added
- Project scaffold: `src/` layout, `pyproject.toml` (hatchling), ruff, mypy `--strict`, pytest + coverage (70% gate), GitHub Actions CI on Ubuntu (Python 3.11, 3.14) and Windows (3.14).
- `logpulse --version`.
- `scripts/download_data.py`: downloads LogHub HDFS_v1 and BGL from Zenodo, verifies MD5, extracts to `data/`, and writes small labelled samples to `tests/data/`.
- Configuration through `config.yaml`, validated by pydantic: unknown keys, invalid regexes and bad values are rejected with readable messages.
- `LogEvent` schema shared by all formats, with normalised levels and timestamps.
- Built-in formats: `hdfs`, `bgl`, `nginx_error`, `nginx_access`, `python`, `syslog_iso`, `syslog`, `json`, plus custom regex formats from config; auto-detection from the first lines of a file.
- Streaming reader: multiline events (stack traces attach to their event), malformed lines skipped, counted and reported, undecodable bytes never crash.
- Drain3 template mining with masking rules from config (block ids, UUIDs, IPs, hex, paths, numbers) and exportable state.
- `logpulse parse PATH`: detected format, parse statistics, throughput, sample events, top templates and malformed-line examples.

- Windowing: fixed and sliding time windows (one streaming implementation for batch and live use) and sessions grouped by an id regex such as HDFS block ids.
- Features per window: template counts over the training vocabulary, totals, error/warning counts and ratios, unique and unseen templates, burst ratio against the previous windows.
- Detectors behind one interface (`fit / score / calibrate / predict / save / load`): z-score baseline, Isolation Forest, PCA reconstruction error. Thresholds come from out-of-fold scores on training windows, never from labels.
- `logpulse train PATH`: fits the configured detector and saves one model file (config, Drain3 state, feature layout, detector, baselines, template co-occurrence).
- `logpulse benchmark --dataset hdfs|bgl`: chronological train/test evaluation with precision, recall, F1, ROC-AUC, PR-AUC, an oracle best-F1 for reference, and per-window latency, written to `results/benchmarks.json` and `results/benchmarks.md`; parsed windows are cached.
- `prediction.FailurePredictor`: interface for a future supervised failure-prediction model (not implemented).
- Full-dataset benchmark results for HDFS_v1 and BGL in `results/`.

- Risk score 0-100 from six capped signals (anomaly score, error-rate increase, critical events, repeated failures, unseen templates, consecutive anomalous windows), with an itemised breakdown and levels LOW / MODERATE / HIGH / CRITICAL.
- Explanations: most deviating templates, potential contributing factors (warnings and errors during and shortly before the window), co-occurring templates, services involved, and rule-based suggestions from `config.yaml`.
- `logpulse analyze PATH -m MODEL`: overall picture, the riskiest windows and why; `--output json` and `--fail-on LEVEL` (exit code 1) for scripts and CI.
- `logpulse report PATH -m MODEL -o report.html|.md|.json`: self-contained HTML report with an inline SVG risk timeline, or Markdown, or JSON.
- `logpulse watch PATH -m MODEL`: follows a growing log through rotation and truncation and alerts on risky windows, with a cooldown for repeats.

- `scripts/demo.py`: reproducible demo on a synthetic web-service log with a database incident; output in `docs/demo/`.
- Opt-in alarm threshold `model.threshold_mads`: median + k median absolute deviations of out-of-fold scores (more recall, less precision).
- `docs/detector-study.md`: why z-score never alarms on BGL, why Isolation Forest collapses on HDFS, and what changed.

### Changed
- Default detector is PCA (Isolation Forest can't flag values beyond its training range; see docs/DECISIONS.md #12).
- Thresholds use 5-fold out-of-fold scores instead of the newest 20% of training windows; the burst feature compares with the median, not the mean, of the previous 10 windows.
- No burst feature for session windows (their predecessors are unrelated sessions): PCA on HDFS F1 0.587 -> 0.672, PR-AUC 0.764 -> 0.929.

### Removed
- pandas from the runtime dependencies: nothing imported it.

### Fixed
- BGL lines without the repeated node field (306 FATAL `Kill job ... timed out` events) were skipped as malformed.
- An HTTP status such as `²` crashed level detection; unknown level names now fall back to keywords, and `Information` and pino's numeric levels are understood.
- Trailing whitespace made Drain3 parameter extraction backtrack exponentially.
- Numbers and IPs ending a sentence (`took 5.`) were not masked.
- One future-dated timestamp swallowed every later event into one window; windowing now restarts after a large jump back in time.
- The database-timeout suggestion rule was quadratic on long lines; rules now see at most 2,000 characters of a line.
- Custom formats named like a built-in format didn't replace it during auto-detection.
- PCA divided by zero when every training window was identical.
- Characters the console can't encode no longer crash the CLI.
- `default_year` is limited to four digits; an invalid custom `timestamp_format` is rejected when the config loads.

- Session mode no longer counts unrelated sessions as "anomalous windows in a row".
- The riskiest-windows lists in `analyze` and in reports showed one incident several times through overlapping sliding windows; they now list distinct stretches of time.
- Identical potential contributing factors are collapsed into one entry with a count.
- mypy failed on Python 3.11 (older numpy stubs) in CI.

- Brackets in log-derived text (session keys, format names) were read as Rich markup: crashes or silently mangled output.
- Template text reached the suggestion rules without the 2,000-character cap (quadratic on very long lines).
- "Anomalous windows in a row" counted one burst once per overlapping sliding window and chained bursts across gaps; it now counts non-overlapping window lengths and resets at a gap.
- A flood of warnings hid later CRITICAL events from a window's explanation; the kept events now favour severity, and services are counted over all of them.
- Identical training windows made rounding noise cross the threshold, flagging every window.
- A log without timestamps gave an empty, clean result (exit 0) and a misleading training error; both now exit 2 and say why.
- Unwritable output paths, a NaN `--threshold`, `--window` on session models, `--fail-on low` and a labels CSV without the expected columns now exit 2 with a message instead of a traceback.

### Security
- Terminal control sequences and lone surrogates in log text are replaced before display.
- `analyze`, `report` and `watch` require `--model-path`: model files are pickles and are never loaded implicitly from the current directory.

[Unreleased]: https://github.com/sidharth-vijayan/logpulse/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/sidharth-vijayan/logpulse/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/sidharth-vijayan/logpulse/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/sidharth-vijayan/logpulse/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/sidharth-vijayan/logpulse/releases/tag/v0.1.0
