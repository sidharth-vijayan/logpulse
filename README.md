# LogPulse

LogPulse is a command-line tool that reads log files, learns what normal activity looks like, and points out the stretches of time that look unusual. For each one it gives a risk score from 0 to 100 and explains where every point came from.

It runs locally on plain log files and can also follow a live log as it grows.

What it does not do: it does not predict failures, and it does not find root causes. It finds activity that differs from what it learned, and lists events that happened around the same time as possible contributing factors.

![logpulse analyze on a log with a database incident](docs/demo/analyze.svg)

## How it works

```mermaid
flowchart LR
    A[Log file] --> B[Parse lines into events]
    B --> C[Group messages into templates]
    C --> D[Cut into windows]
    D --> E[Count features per window]
    E --> F[Score with a detector]
    F --> G[Risk score and explanation]
```

1. **Parse.** Each line becomes an event with a timestamp, level, source and message. The format is detected automatically; stack traces stay attached to the line they belong to, and lines that can't be parsed are counted and skipped.
2. **Templates.** [Drain3](https://github.com/logpai/Drain3) groups messages that differ only in their variables, so `Receiving block blk_123 src: /10.0.0.1` and `Receiving block blk_456 src: /10.0.0.2` both become `Receiving block <BLK> src: /<IP>`.
3. **Windows.** Events are grouped into fixed or sliding time windows (for example 5 minutes), or into sessions keyed by an id such as an HDFS block.
4. **Features.** For each window: how often each template appeared, the total volume, the share of errors and warnings, and how many templates were never seen in training.
5. **Detection.** A model trained on a healthy log scores how unusual each window is. Three detectors are available: a z-score baseline, Isolation Forest and PCA (the default). The alarm threshold is set from the training data alone, without labels.
6. **Risk score.** Six simple signals add up to a score out of 100: the detector's score, the error rate compared to training, critical events, repeated failures, never-seen templates, and how many unusual windows came in a row. Scores map to LOW (below 30), MODERATE, HIGH (60+) and CRITICAL (80+). The weights live in [config.yaml](config.yaml).
7. **Explanation.** For a risky window LogPulse shows the score breakdown, the templates that deviate most from what was expected, nearby warnings and errors, and plain-English suggestions.

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/sidharth-vijayan/logpulse.git
cd logpulse
python -m venv .venv
.venv\Scripts\activate          # on Linux or macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

Train a model on a log from a period when things were healthy, then analyse another log with it:

```bash
logpulse train healthy.log -o models/app.joblib
logpulse analyze today.log -m models/app.joblib
```

The other commands:

```bash
logpulse parse app.log                                     # check how a log is parsed
logpulse report today.log -m models/app.joblib -o report.html   # HTML, Markdown or JSON report
logpulse watch /var/log/app.log -m models/app.joblib       # follow a live log, alert on HIGH and above
logpulse benchmark --dataset hdfs                          # evaluate the detectors on a public dataset
```

A few useful options:

- `analyze -o json --fail-on high` prints JSON and exits with code 1 if any window reaches HIGH, which is handy in scripts and CI.
- `train --model iforest` picks a different detector.
- `--config config.yaml` changes any setting. The [config file](config.yaml) lists every option with its default and a comment.

Exit codes are 0 for success, 1 when `--fail-on` is triggered, and 2 for bad input such as an unknown format or an unreadable model.

### Supported formats

HDFS, BGL, nginx access and error logs, Python `logging` output, syslog (classic and ISO timestamps) and JSON lines. For anything else, add a regular expression with named groups under `custom_formats` in the config file.

## Demo

`scripts/demo.py` builds a realistic example from scratch. It generates two healthy days of logs from a small web service and a third day in which the database slows down, its connection pool runs out, checkout requests fail and a circuit breaker opens. It then trains on the healthy days and analyses the third.

```bash
python scripts/demo.py
```

The output is the screenshot at the top of this page. The risk score rises to MODERATE as slow queries build up, to HIGH when the pool starts timing out, and peaks at 87 (CRITICAL) when the circuit breaker opens. It drops back to LOW once the service recovers. One quiet window at night also reaches MODERATE, which is the kind of occasional false alarm a threshold set on normal data will produce.

The same day as an HTML report:

![LogPulse HTML report for the demo incident](docs/demo/report.png)

The script is seeded, so it produces the same output every time. The full text output is in [docs/demo/analyze.txt](docs/demo/analyze.txt).

## Results

The detectors were evaluated on two public datasets from [LogHub](https://github.com/logpai/loghub): HDFS (11.2 million lines, labelled per storage block) and BGL (4.7 million lines from a supercomputer, labelled per line). To download them:

```bash
python -I scripts/download_data.py
```

Each dataset is split by time. Detectors learn from the normal windows in the first 60% and are tested on the remaining 40%. The alarm threshold is chosen without looking at any labels; the labels are only used to compute the scores below.

**HDFS** (one window per block, 230,025 test windows, 2.5% anomalous)

| Detector | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| z-score | 0.960 | 0.352 | 0.516 | 0.999 |
| Isolation Forest | 0.048 | 0.000 | 0.000 | 0.804 |
| PCA (default) | 0.947 | 0.521 | 0.672 | 0.998 |

**BGL** (60-minute windows every 30 minutes, 2,896 test windows, 15.3% anomalous)

| Detector | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| z-score | 0.000 | 0.000 | 0.000 | 0.856 |
| Isolation Forest | 0.667 | 0.014 | 0.027 | 0.874 |
| PCA (default) | 1.000 | 0.454 | 0.624 | 0.949 |

PCA does best on both datasets. When it raises an alarm it is almost always right, but it catches only about half of the anomalous windows. The z-score baseline ranks HDFS blocks very well (ROC-AUC 0.999), but its threshold is too strict on BGL and never fires there. Isolation Forest performs poorly on both, because it can't score values outside the range it saw during training.

Scoring each window takes well under a millisecond with PCA. More columns (PR-AUC, the best possible F1, latency) are in [results/benchmarks.md](results/benchmarks.md), and the reasons behind these numbers are worked through in the [detector study](docs/detector-study.md).

The detectors are only one part of the risk score. When a model was trained on raw BGL logs that included incidents, as would happen with real unlabelled logs, the detector alone found almost nothing. The full risk score still flagged 79% of the problem windows at MODERATE or above, with a precision of 0.62. Details are in [docs/DECISIONS.md](docs/DECISIONS.md) (section 21).

Leaving out signals one at a time shows which part does the work, and it depends on the log. On BGL, where problems are logged as errors, the simple rules do it, and removing the detector changes nothing measurable (F1 0.70 with it, 0.71 without). On HDFS, where bad blocks rarely log an error, the rules alone find nothing: with a healthy training log, F1 is 0.62 with the detector and 0 without it. The detector does need that healthy log. Trained on HDFS with its incidents included, it finds almost none of them. See the [ablation study](docs/ablation-study.md).

### Can it predict failures?

Not usefully, at least on BGL. LogPulse detects problems as they happen. To check whether the logs could also warn ahead of time, a gradient-boosted model was trained on BGL, using the administrators' alert tags as failure labels. It was asked, after each quiet 10-minute window, whether a failure would start within the next hour.

On 85 days of test data it scored a ROC-AUC of 0.517, where 0.5 is a coin flip. Its warnings were right 10.2% of the time, against 9.7% for a random guess. Longer horizons and simple rules did no better. The same code finds a warning sign when one is planted in a synthetic log, so the result reflects the data: on BGL, the first visible sign of a failure is usually the failure itself, which is when detection reacts. The [prediction study](docs/prediction-study.md) has the full setup and numbers.

## Reproducibility

- `train` saves a small `model.json` next to each model. It records what the model was trained on (with a SHA-256 hash of the log), the settings, the detector's threshold and the git commit, and it can be read without loading the model.
- `benchmark --track` logs each run to [MLflow](https://mlflow.org), so results from different versions can be compared in `mlflow ui`. MLflow is optional and installed separately with `pip install mlflow`, because one of drain3's dependencies is pinned to an old version that MLflow can't use. Reinstalling LogPulse puts that old version back, so install MLflow again afterwards.
- On every push, CI runs a small benchmark on a sample of HDFS and fails if any detector's scores drop below a saved baseline ([results/ci-baseline.json](results/ci-baseline.json)). This catches changes that quietly break detection.

## Limitations

- Model files are Python pickles. Loading one can run code, so only load models you trained yourself.
- Logs must be UTF-8. UTF-16 files, such as those written by `>` in Windows PowerShell 5.1, are not supported.
- Time windows need timestamps, and they assume lines arrive roughly in time order.
- Syslog lines without a year get the current year, so a log that crosses New Year will appear to go back in time.
- Session mode (HDFS blocks) keeps every open session in memory until the log ends, unless `windows.session_idle_seconds` is set. It also needs complete sessions: a log cut in the middle produces half-sessions that look anomalous.
- `watch` can recover lines from a rotated log file only while that file is still in the same folder. If the rotation compresses or moves it straight away, the last few lines may be missed.

## Future work

- Try other detectors, such as an autoencoder or text embeddings of the templates, and compare them against the tables above.
- Failure prediction for one narrower kind of failure, or with days of history instead of an hour. On BGL as a whole it was no better than chance (see the prediction study).
- A PyPI package and a Docker image for running `watch` next to a service.

## Development

```bash
ruff check . && ruff format --check .
mypy
coverage run -m pytest && coverage report
```

CI runs these on Ubuntu and Windows, along with the benchmark check described above. Every design choice, the alternatives that were considered, and the bugs found along the way are written up in [docs/DECISIONS.md](docs/DECISIONS.md). Changes per version are in [CHANGELOG.md](CHANGELOG.md).

```text
src/logpulse/
  cli.py          commands
  parsing/        reading files, log formats, Drain3 templates
  windows.py      time windows and sessions
  features.py     per-window feature vectors
  detectors.py    z-score, Isolation Forest, PCA
  risk.py         the 0-100 risk score
  explain.py      explanations and suggestions
  report.py       HTML, Markdown and JSON reports
  watch.py        following a live file
  evaluate.py     benchmarks
scripts/          dataset download, demo, CI quality check
docs/             design decisions, studies, demo output
```

## Credits

- LogHub: Zhu et al., *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*, ISSRE 2023. The datasets are free for research and academic use, and the samples in `tests/data/` come from them.
- HDFS: Xu et al., *Detecting Large-Scale System Problems by Mining Console Logs*, SOSP 2009.
- BGL: Oliner and Stearley, *What Supercomputers Say*, DSN 2007.
- Drain: He et al., *Drain: An Online Log Parsing Approach with Fixed Depth Tree*, ICWS 2017, used through the [Drain3](https://github.com/logpai/Drain3) library.
