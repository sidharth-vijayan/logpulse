# LogPulse

Local-first CLI that turns raw logs into structured events, finds unusual stretches of activity, and explains why they look risky.

> **Status: Week 1 of 4.** The parsing layer works end to end: formats, auto-detection, multiline events, Drain3 templates. Windowing, detectors, risk scoring and reports are in progress; see [CHANGELOG.md](CHANGELOG.md).

**What it is, and what it isn't.** LogPulse does unsupervised *anomaly detection* plus a transparent, rule-based *risk score*. It does **not** predict failures, and events shown next to an anomaly are *potential contributing factors*, never a root cause.

## How it works

```mermaid
flowchart LR
    A[Log file] --> B["Reader<br/>streaming · multiline<br/>malformed lines counted"]
    B --> C["Format parser<br/>auto-detected"]
    C --> D["Drain3<br/>templates"]
    D --> E["Windows / sessions<br/>(Week 2)"]
    E --> F["Features<br/>(Week 2)"]
    F --> G["Detectors: z-score,<br/>Isolation Forest, PCA<br/>(Week 2)"]
    G --> H["Risk score 0-100<br/>+ explanation<br/>(Week 3)"]
```

## Install

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; elsewhere: source .venv/bin/activate
pip install -e ".[dev]"
```

Requires Python 3.11+.

## Usage

```bash
logpulse parse app.log                          # auto-detect the format
logpulse parse HDFS.log --format hdfs -n 5      # force a format, show 5 sample events
logpulse parse app.log --config config.yaml     # custom formats, masking, Drain3 settings
```

`parse` prints the detected format, line/event/malformed counts, throughput, sample events, the most frequent templates and examples of skipped lines. On the full HDFS_v1 dataset:

```text
+------------------------ Parse summary ------------------------+
| File       data\HDFS_v1\HDFS.log                              |
| Format     hdfs (auto-detected: parses 100% of sampled lines) |
| Lines      11,175,629 (0 blank)                               |
| Events     11,175,629                                         |
| Malformed  0                                                  |
| Templates  45                                                 |
| Speed      23,104 lines/s (483.7 s)                           |
+---------------------------------------------------------------+
| Tpl |     Count | Share | Template                                       |
|   1 | 1,723,232 | 15.4% | Receiving block <BLK> src: /<IP> dest: /<IP>   |
|   3 | 1,706,728 | 15.3% | PacketResponder <NUM> for block <BLK> <*>      |
|   2 |   575,061 |  5.1% | BLOCK* NameSystem.allocateBlock: <PATH> <BLK>  |
|  35 |   356,207 |  3.2% | <IP>:Got exception while serving <BLK> to /<IP>: |
```

| Format | Example |
|---|---|
| `hdfs` | `081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_...` |
| `bgl` | `- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 ... RAS KERNEL INFO ...` |
| `nginx_error` | `2026/11/30 10:00:00 [error] 812#812: *41 connect() failed (111: Connection refused) ...` |
| `nginx_access` | `10.0.0.1 - - [30/Nov/2026:10:00:00 +0530] "GET /api/users/42 HTTP/1.1" 503 120 "-" "curl/8"` |
| `python` | `2026-11-30 10:00:00,123 - app.db - ERROR - query failed` (+ traceback lines) |
| `syslog_iso` | `2026-11-30T10:00:00.123456+05:30 web01 nginx[812]: worker process 813 exited` |
| `syslog` | `Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure; ...` |
| `json` | one JSON object per line; `message`/`msg`, `level`/`levelname`, `timestamp`/`@timestamp`/`ts`, ... |

Anything else: add a regex with named groups under `custom_formats` in [`config.yaml`](config.yaml), which documents every option and its default.

Exit codes: `0` success; `2` bad arguments, config or input (unknown format, nothing detected, invalid config).

## Datasets

```bash
python -I scripts/download_data.py
```

Downloads LogHub's HDFS_v1 (187 MB zip) and BGL (57 MB zip) from Zenodo, verifies their MD5 checksums, extracts them into `data/` (about 2.8 GB in total, gitignored) and writes small labelled samples to `tests/data/`. Re-running skips finished work.

## Development

```bash
ruff check . && ruff format --check .
mypy
coverage run -m pytest && coverage report
```

CI runs the same checks on Ubuntu (Python 3.11, 3.14) and Windows (3.14). Design decisions and their alternatives are recorded in [docs/DECISIONS.md](docs/DECISIONS.md).

## Credits

- LogHub datasets: Zhu et al., *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*, ISSRE 2023. Free for research and academic use; the samples in `tests/data/` come from it.
- HDFS: Xu et al., *Detecting Large-Scale System Problems by Mining Console Logs*, SOSP 2009. BGL: Oliner & Stearley, *What Supercomputers Say*, DSN 2007.
- Drain: He et al., *Drain: An Online Log Parsing Approach with Fixed Depth Tree*, ICWS 2017, via the [Drain3](https://github.com/logpai/Drain3) library.
