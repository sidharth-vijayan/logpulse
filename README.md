# LogPulse

Local-first CLI that turns raw logs into structured events, finds unusual stretches of activity, and explains why they look risky.

> **Status: Week 4 of 4 (in progress).** Parsing, windowing, three detectors, risk scoring, explanations and all six commands (`parse`, `train`, `benchmark`, `analyze`, `report`, `watch`) work end to end, with real LogHub numbers below. Now: real-data validation (first results below), detector tuning, a demo, README polish. See [CHANGELOG.md](CHANGELOG.md).

**What it is, and what it isn't.** LogPulse does unsupervised *anomaly detection* plus a transparent, rule-based *risk score*. It does **not** predict failures, and events shown next to an anomaly are *potential contributing factors*, never a root cause.

## How it works

```mermaid
flowchart LR
    A[Log file] --> B["Reader<br/>streaming · multiline<br/>malformed lines counted"]
    B --> C["Format parser<br/>auto-detected"]
    C --> D["Drain3<br/>templates"]
    D --> E["Windows / sessions<br/>fixed · sliding · by id"]
    E --> F["Features<br/>template counts + stats"]
    F --> G["Detectors: z-score,<br/>Isolation Forest, PCA"]
    G --> H["Risk score 0-100<br/>+ explanation"]
    H --> I["analyze · report · watch"]
```

1. **Parse**: each line becomes an event (timestamp, level, host, process, message); Drain3 turns messages into templates such as `Receiving block <BLK> src: /<IP> dest: /<IP>`.
2. **Window**: events are grouped into time windows (fixed or sliding) or sessions (e.g. every line about one HDFS block).
3. **Featurise**: per window, how often each known template occurred, plus volume, error/warning ratios, unseen templates and a burst ratio.
4. **Detect**: a model trained on normal windows scores how unusual each new window is; the alarm threshold comes from out-of-fold scores on the training windows, not from labels.
5. **Score and explain**: six transparent signals add up to a 0-100 risk score, with every point itemised. Risky windows list the templates that deviate most, potential contributing factors, co-occurring templates, the services involved and rule-based suggestions.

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

logpulse train healthy.log -o models/app.joblib             # learn what normal looks like (PCA)
logpulse analyze today.log -m models/app.joblib             # riskiest windows and why
logpulse analyze today.log -m models/app.joblib -o json --fail-on high   # for scripts and CI
logpulse report today.log -m models/app.joblib -o report.html            # or .md / .json
logpulse watch /var/log/app.log -m models/app.joblib        # follow live, alert at HIGH+

logpulse benchmark --dataset hdfs               # evaluate all detectors on LogHub HDFS_v1
logpulse benchmark --dataset bgl -m iforest,pca # or a subset, on BGL
```

`analyze` prints the overall picture (windows scored, how many at each risk level, the peak), a table of the riskiest windows with their main signals, and for the riskiest one: why it scored what it did, the most unusual templates, potential contributing factors and suggestions. `--window` and `--threshold` override the trained values; `--format` overrides the trained format.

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

Exit codes: `0` success; `1` `analyze --fail-on LEVEL` and some window reached that level; `2` bad arguments, config or input (unknown format, nothing detected, invalid config, unreadable model).

## Datasets

```bash
python -I scripts/download_data.py
```

Downloads LogHub's HDFS_v1 (187 MB zip) and BGL (57 MB zip) from Zenodo, verifies their MD5 checksums, extracts them into `data/` (about 2.8 GB in total, gitignored) and writes small labelled samples to `tests/data/`. Re-running skips finished work.

## Benchmarks

`logpulse benchmark` on the full LogHub datasets. Windows are split by time: detectors learn from the normal windows in the first 60% and are scored on the remaining 40%. Thresholds are set without labels (99th percentile of out-of-fold training scores), and test labels are used only to compute the metrics. Full protocol: [docs/DECISIONS.md](docs/DECISIONS.md) #13. Raw numbers: [results/benchmarks.json](results/benchmarks.json).

**HDFS_v1**: 11,175,629 lines, 45 templates; one window per block (session); 333,878 normal training windows; 230,025 test windows (2.5% anomalous).

| Detector | Precision | Recall | F1 | ROC-AUC | PR-AUC | Oracle F1* | ms/window |
|---|---|---|---|---|---|---|---|
| z-score | 0.957 | 0.352 | 0.515 | **0.999** | **0.964** | 0.929 | 0.01 |
| Isolation Forest | 0.065 | 0.011 | 0.019 | 0.867 | 0.266 | 0.550 | 15.6 |
| **PCA** (default) | **0.963** | **0.422** | **0.587** | 0.990 | 0.764 | 0.683 | 0.37 |

**BGL**: 4,747,963 lines, 1,126 templates; 60-minute windows every 30 minutes; 3,460 normal training windows; 2,896 test windows (15.3% anomalous).

| Detector | Precision | Recall | F1 | ROC-AUC | PR-AUC | Oracle F1* | ms/window |
|---|---|---|---|---|---|---|---|
| z-score | 0.000 | 0.000 | 0.000 | 0.856 | 0.595 | 0.609 | 0.02 |
| Isolation Forest | 0.667 | 0.014 | 0.027 | 0.874 | 0.462 | 0.579 | 13.8 |
| **PCA** (default) | **1.000** | **0.454** | **0.624** | **0.949** | **0.813** | 0.720 | 0.33 |

\* Best F1 over all thresholds, picked with the test labels. Reference only: a real deployment can't do this.

Reading the numbers: with thresholds set without labels, PCA has the best F1 on both datasets. It is conservative: when it alarms it is almost always right (precision 0.96-1.00), but it catches 42-45% of anomalous windows. The z-score baseline ranks HDFS blocks best (ROC-AUC 0.999, oracle F1 0.929), so there its threshold, not its ranking, is the weak point. On BGL its threshold never fires. Isolation Forest is weak on both, because it can't score values beyond its training range. See DECISIONS #12. Closing the gap between F1 and oracle F1 (threshold placement) is the clearest room for improvement. Measured on Windows 11, Python 3.14, scikit-learn 1.9.1; latency is featurise + score for one window.

### Risk score on real logs

The benchmark above scores the detectors alone. To check the whole `train` → `analyze` path, a model was trained with default settings (PCA, 5-minute windows every minute) on the first 60% of BGL, *including* its incidents, as you would on an unlabelled production log, and the other 40% was analysed (52,305 windows, 7.6% labelled):

| Flagged when | Precision | Recall | F1 |
|---|---|---|---|
| detector says anomalous | 0.164 | 0.009 | 0.017 |
| risk ≥ MODERATE | 0.623 | 0.786 | 0.695 |
| risk ≥ HIGH | 0.698 | 0.031 | 0.060 |

The detector alone barely tracks the labels in this setting, because training data that contains incidents teaches it that they are normal. The rule-based signals (error rate against the training baseline, critical events, repeated failures, unseen templates) carry most of the risk score's value. With the benchmark's 60-minute windows every 30 minutes instead, risk ≥ MODERATE gets precision 0.731, recall 0.703, F1 0.717, so the result doesn't hinge on the window size. HIGH and CRITICAL are rare and mostly right; MODERATE is the useful "look here" level. Training and analysis took about 4 and 3.5 minutes for 2.8M and 1.9M lines. Details: docs/DECISIONS.md #21.

## Limitations

- **Anomaly detection, not failure prediction.** An unusual window is not necessarily a failing system, and a failure that looks like normal traffic won't be flagged. Contributing factors are correlations in time, not causes.
- **Trust model files like code.** Models are pickles (joblib, plus Drain3's jsonpickle state): loading one can run code. Only load models you trained.
- **Input:** UTF-8 (with or without BOM). UTF-16 files, such as PowerShell 5.1's `>` redirection, are not decoded. There is no cap on line length.
- **Time order:** windows assume roughly ordered timestamps. A late line joins the current window; a jump back of more than max(window, 1 hour) restarts windowing, which can split the windows around the jump. Year-less syslog timestamps get one fixed year, so a log spanning New Year goes backwards.
- **Sessions** (HDFS block ids) are kept in memory until the input ends; `watch` needs a time-window model. Sessions must be complete: a log cut in the middle (a rotated file, or a slice) leaves half-sessions at both ends, which look anomalous and inflate the trained threshold.
- **`watch`:** lines written in the last poll before a rotation can be missed; line numbers count from when watching started; the newest event is processed only when the next line arrives (it might still get continuation lines); cooldown keys are never forgotten (fine for days of running, not months).
- **Reports:** the timeline's level bands use the default thresholds. JSON output lists every window, so it gets large on big logs (230 MB for 1M HDFS lines in session mode); the HTML report stays small (under 200 KB).
- **z-score baseline:** under out-of-fold calibration its threshold can become too high to fire (recall 0 on BGL; see docs/DECISIONS.md #12). PCA is the default.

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
