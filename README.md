# LogPulse

Local-first CLI that turns raw logs into structured events, finds unusual stretches of activity, and explains why they look risky.

> **Status: v0.1.0 (2026-12-07).** Parsing, windowing, three detectors, risk scoring, explanations and all six commands (`parse`, `train`, `benchmark`, `analyze`, `report`, `watch`) work end to end. The numbers below come from the full LogHub datasets, along with real-data validation, a detector study and a reproducible demo. See [CHANGELOG.md](CHANGELOG.md).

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
pip install mlflow                # optional, for benchmark --track (see note below)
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
logpulse benchmark --dataset hdfs --track       # also log the runs to MLflow (mlflow ui to browse)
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

## Demo

A reproducible end-to-end run on a synthetic web-service log: two healthy days to learn from, then a day with a database incident. Slow queries pile up, the connection pool times out, checkout requests fail, a circuit breaker opens, and the service recovers.

```bash
python scripts/demo.py            # writes docs/demo/analyze.txt and docs/demo/report.html
python scripts/demo.py out/       # or anywhere else
```

The script is seeded and runs the real `train`, `analyze` and `report` commands. Generated logs and the model go to a temporary folder. Results: [analyze output](docs/demo/analyze.txt) · [HTML report](docs/demo/report.html) (download it to view; GitHub shows HTML as source).

Excerpt of `docs/demo/analyze.txt`:

```text
┌────────────────────────── Analysis ───────────────────────────┐
│ File         incident.log                                     │
│ Model        pca, threshold 2.421; fixed 300 s windows        │
│ Events       71,814 (0 malformed lines skipped)               │
│ Windows      288 scored, 15 anomalous                         │
│ Risk levels  LOW 277   MODERATE 3   HIGH 7   CRITICAL 1       │
│ Peak risk    87/100 CRITICAL  2026-11-30 14:40:00 to 14:45:00 │
└───────────────────────────────────────────────────────────────┘
│ Why this score                                                                                  │
│ │ anomaly_score         │ 35 / 35  │ anomaly score 45 vs alarm threshold 2.42 (typical 0.237) │ │
│ │ error_rate            │ 20 / 20  │ error rate 48.4% vs 0% in training                       │ │
│ │ repeated_failures     │ 10 / 10  │ 116 timeout/failure events                               │ │
│ │ consecutive_anomalies │ 10 / 10  │ 4th anomalous window in a row                            │ │
│ │ unseen_templates      │ 6.7 / 10 │ 2 templates never seen in training                       │ │
│ │ critical_events       │ 5 / 15   │ 1 critical event                                         │ │
│ Most unusual templates                                                                          │
│ │ connection pool timed out after <NUM> s (<NUM>/<NUM> connections busy)   │ 116   │ 0.0      │ │
│ │ (never seen in training)                                                 │       │          │ │
│ │ slow query took <NUM> ms: orders by user                                 │ 40    │ 2.5      │ │
│ Suggestions:                                                                                    │
│   - Database timeouts: check database health, slow queries and the connection-pool size.        │
```

The risk score climbs to MODERATE as slow queries build up (14:05) and to HIGH once the pool starts timing out (14:25). It peaks when the circuit breaker opens, then falls back to LOW after recovery. One quiet-night window also reaches MODERATE: the threshold is a 99% quantile of normal activity, so occasional false alarms are expected. Events listed next to a window are potential contributing factors, not root causes.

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
| z-score | **0.960** | 0.352 | 0.516 | **0.999** | **0.965** | 0.929 | 0.01 |
| Isolation Forest | 0.048 | 0.000 | 0.000 | 0.804 | 0.095 | 0.304 | 15.7 |
| **PCA** (default) | 0.947 | **0.521** | **0.672** | 0.998 | 0.929 | 0.929 | 0.34 |

**BGL**: 4,747,963 lines, 1,126 templates; 60-minute windows every 30 minutes; 3,460 normal training windows; 2,896 test windows (15.3% anomalous).

| Detector | Precision | Recall | F1 | ROC-AUC | PR-AUC | Oracle F1* | ms/window |
|---|---|---|---|---|---|---|---|
| z-score | 0.000 | 0.000 | 0.000 | 0.856 | 0.595 | 0.609 | 0.02 |
| Isolation Forest | 0.667 | 0.014 | 0.027 | 0.874 | 0.462 | 0.579 | 13.8 |
| **PCA** (default) | **1.000** | **0.454** | **0.624** | **0.949** | **0.813** | 0.720 | 0.33 |

\* Best F1 over all thresholds, picked with the test labels. Reference only: a real deployment can't do this.

Reading the numbers: with thresholds set without labels, PCA has the best F1 on both datasets. It is conservative: when it alarms it is almost always right (precision 0.95-1.00), but it catches 45-52% of anomalous windows. The z-score baseline ranks HDFS blocks best (ROC-AUC 0.999), so there its threshold, not its ranking, is the weak point. On BGL its threshold never fires. Isolation Forest is weak on both: it can't score values beyond its training range, and HDFS's normal traffic changes during the training period.

A [detector study](docs/detector-study.md) explains these results using validation splits inside the training period, never the test labels. It led to one change: no burst feature for sessions, since the previous sessions are unrelated blocks. That raised PCA on HDFS from F1 0.587 to 0.672 and PR-AUC from 0.764 to 0.929. It also added an opt-in threshold, `model.threshold_mads: 10`, which trades precision for recall. With it, PCA on BGL reaches F1 0.72 (precision 0.61) and z-score finally alarms there. It is not the default because false alarms are what get an alerting tool switched off. Measured on Windows 11, Python 3.14, scikit-learn 1.9.1; latency is featurise + score for one window.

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
- **Timestamps:** time windows need them. Events before the first timestamped line are skipped, later ones without a timestamp join the current window, and a log with no timestamps at all is an error rather than an empty result.
- **Time order:** windows assume roughly ordered timestamps. A late line joins the current window; a jump back of more than max(window, 1 hour) restarts windowing, which can split the windows around the jump. Year-less syslog timestamps get one fixed year, so a log spanning New Year goes backwards.
- **Sessions** (HDFS block ids) are kept in memory until the input ends, unless `windows.session_idle_seconds` closes them after a quiet spell; `watch` needs that setting to score sessions live. Sessions must be complete: a log cut in the middle (a rotated file, or a slice) leaves half-sessions at both ends, which look anomalous and inflate the trained threshold.
- **`watch`:** after a rotation, the renamed file is drained only if it is still in the same directory (not yet compressed or moved); with copytruncate, lines written between the last poll and the truncation are lost; line numbers count from when watching started; the newest event is processed only when the next line arrives (it might still get continuation lines).
- **Reports:** the timeline's level bands use the default thresholds. JSON output lists every window, so it gets large on big logs (230 MB for 1M HDFS lines in session mode); the HTML report stays small (under 200 KB).
- **z-score baseline:** with the default quantile threshold it never fires on BGL (recall 0; see [docs/detector-study.md](docs/detector-study.md)). PCA is the default; `threshold_mads` makes z-score usable at lower precision.

## Reproducibility and MLOps

- **Model cards:** `train` writes `model.json` beside `model.joblib`: the model file's sha256, the training log's sha256, the LogPulse version and git commit, the detector and its threshold, and the full config. It can be read without unpickling the model.
- **Experiment tracking:** `benchmark --track` logs one MLflow run per detector: metrics, the config, sha256 hashes of the log and labels, the environment and the git commit, plus `benchmarks.json`/`.md` as artifacts. The store is local (`mlflow.db`, or `MLFLOW_TRACKING_URI`); `mlflow ui` compares runs.
- **Quality gate in CI:** every push benchmarks the committed HDFS sample (100 blocks, deterministic) with tracking on, and [scripts/check_quality.py](scripts/check_quality.py) fails the build if any detector's precision, recall, F1, ROC-AUC or PR-AUC fell more than 0.01 below [results/ci-baseline.json](results/ci-baseline.json). The MLflow store is kept as a build artifact.
- **Why MLflow is installed separately:** drain3 0.9.11 pins `cachetools==4.2.1` and MLflow needs `cachetools>=5`, so pip refuses them as one install. Installed afterwards, pip warns about the pin, but drain3 works with the newer cachetools (the full test suite and the quality gate run that way in CI). Reinstalling LogPulse puts cachetools back to 4.2.1 and breaks MLflow's import, so run `pip install mlflow` again afterwards. With 40 test sessions this catches changes that break detection; it does not measure accuracy on real logs (the full benchmarks above do).

## Development

```bash
ruff check . && ruff format --check .
mypy
coverage run -m pytest && coverage report
```

CI runs the same checks on Ubuntu (Python 3.11, 3.14) and Windows (3.14), plus the model quality gate. After a deliberate change in results, refresh the baseline: run the gate's benchmark command (see `.github/workflows/ci.yml`) and copy its `benchmarks.json` over `results/ci-baseline.json`. Design decisions and their alternatives are recorded in [docs/DECISIONS.md](docs/DECISIONS.md).

## Credits

- LogHub datasets: Zhu et al., *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*, ISSRE 2023. Free for research and academic use; the samples in `tests/data/` come from it.
- HDFS: Xu et al., *Detecting Large-Scale System Problems by Mining Console Logs*, SOSP 2009. BGL: Oliner & Stearley, *What Supercomputers Say*, DSN 2007.
- Drain: He et al., *Drain: An Online Log Parsing Approach with Fixed Depth Tree*, ICWS 2017, via the [Drain3](https://github.com/logpai/Drain3) library.
