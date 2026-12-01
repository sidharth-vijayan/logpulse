# Changelog

All notable changes to this project are documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [SemVer](https://semver.org/).

## [Unreleased]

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

### Fixed
- BGL lines without the repeated node field (306 FATAL `Kill job ... timed out` events) were skipped as malformed.
