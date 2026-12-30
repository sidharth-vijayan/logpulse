# Design decisions

Short records of what was chosen, why, and what else was considered. Newest last.

---

## 1. Project layout and tooling (2026-12-01)

**Chosen:** `src/` layout; one `pyproject.toml` holding packaging (hatchling), ruff, mypy, pytest and coverage settings; `mypy --strict` on `src/` and `scripts/`; GitHub Actions on Ubuntu (Python 3.11 and 3.14) and Windows (3.14).

**Why:**
- The `src/` layout forces tests to import the *installed* package, so packaging mistakes (missing files, wrong entry point) fail in CI instead of on a user's machine.
- One config file instead of `setup.cfg` + `tox.ini` + `mypy.ini` + `.coveragerc`.
- Strict typing from day one is far cheaper than retrofitting it.
- 3.11 is the minimum supported version, 3.14 the development version, and Windows the development OS, so CI covers all three.
- Runtime dependencies are only what the code imports. pandas was in the original stack but was never needed: windows, features and metrics are streaming counters and numpy arrays (#6, #10). It was removed on 2026-12-07 rather than make every install download it.

**Alternatives:** flat layout (tests can silently import uninstalled code); setuptools (works, but needs extra config to ship non-Python files such as report templates); pytest-cov (a wrapper around `coverage`: one more dependency, no new capability); types-PyYAML (a stub package for code that barely touches that API; untyped libraries get `ignore_missing_imports` instead, and our side of every boundary is typed).

---

## 2. Configuration: pydantic models + YAML (2026-12-01)

**Chosen:** pydantic models hold every default in code; `config.yaml` documents the same values; unknown keys are rejected (`extra="forbid"`); regexes are compiled during validation. A test fails if `config.yaml` drifts from the code defaults.

**Why:** a typo fails at load time with a precise path (`parsing.drain.sim_th: Input should be less than 1`) instead of silently falling back to a default. Validation happens once at the boundary, so the rest of the code can trust its config. Defaults have one source of truth.

**Alternatives:** plain dicts (no validation, typos ignored); dataclasses plus hand-written checks (re-implementing pydantic); pydantic-settings (env-var layering we don't need, one more dependency).

---

## 3. One event schema for every format (2026-12-01)

**Chosen:** a pydantic `LogEvent` (timestamp, source, level, message, template_id, template, host, process, params, raw, plus `line_no` and an `extra` dict). Levels are normalised to six values (`WARNING` → `WARN`, `SEVERE` → `ERROR`, `FATAL` → `CRITICAL`, ...). Timestamps are naive; values that carry a UTC offset are converted to UTC.

**Why:** every format maps into the same shape, so windowing and features never care where a line came from. `extra` holds format-specific fields (pid, HTTP status, BGL's label) without growing the core schema. Python raises `TypeError` when comparing naive and offset-aware datetimes, so they are normalised once, at parse time.

**Alternatives:** a class per format (downstream code would branch on format); a pandas DataFrame per file (breaks streaming); timezone-aware everywhere (HDFS, BGL's local time and BSD syslog carry no offset, so one would have to be invented).

**Watch out:** BGL's ground-truth label sits in `extra["label"]` for evaluation only. It must never become a feature (label leakage).

---

## 4. Formats are data, not classes (2026-12-01)

**Chosen:** each built-in format is a `FormatSpec`: a regex with named groups, a timestamp format and a multiline flag. Custom formats in `config.yaml` use exactly the same mechanism. JSON Lines is the only special-cased parser (it maps common key names such as `msg`, `levelname` or `@timestamp`). Level comes from the format's level field; failing that, from the HTTP status (5xx → ERROR, 4xx → WARN); failing that, from a keyword guess (`panic` → CRITICAL, `failed` → ERROR, ...); otherwise it is UNKNOWN, not a made-up INFO.

**Why:** adding a format is a few lines of data and no new code path, and users get the same power as the built-ins. The keyword guess is coarse, but it keeps error-rate signals meaningful for level-less formats such as BSD syslog.

**Alternatives:** a class per format (more code; users can't extend it without Python); grok patterns (another dialect and dependency); a generic "find a timestamp anywhere" parser (fragile and ambiguous).

**Known limits:** BSD syslog has no year, so `default_year` (or the current year) is assumed and a log spanning New Year goes backwards. The default `PATH` mask also covers URL paths, so nginx access logs group all endpoints into one template unless that rule is removed.

---

## 5. Format auto-detection (2026-12-01)

**Chosen:** sample the first 200 non-blank lines, try every format, and pick the one that parses the largest share, provided it parses at least 50%. Ties go to custom formats first, then built-ins in order of specificity.

**Why:** the regexes are anchored and specific, so false matches are rare and a plain match rate is enough. It is cheap (formats × 200 lines) and transparent: the CLI prints the share. The 50% bar is lenient on purpose, because stack-trace lines count against multiline formats.

**Alternatives:** always requiring `--format` (worse first-run experience); scoring by number of extracted fields (more complex, little gain); ML-based detection (overkill).

---

## 6. Streaming, multiline and malformed lines (2026-12-01)

**Chosen:** read bytes line by line, decode as UTF-8 with `errors="replace"` (BOM and CRLF stripped), and yield events from a generator. A line the format accepts starts an event. In multiline formats, a rejected line is a continuation of the previous event (capped at 200 lines per event). Everywhere else, and before the first event, it is malformed: skipped, counted, and the first five kept as examples with line numbers. Templates are mined from the first line only.

**Why:** memory stays flat whatever the file size (HDFS.log is 1.5 GB), and garbage bytes cannot crash the parser. Stack traces stay with the event that logged them. Mining only the first line keeps one log statement as one template, however deep the trace.

**Alternatives:** reading whole files or `pandas.read_csv` (memory); text-mode reads (crash, or differ by platform, on bad bytes); Filebeat-style continuation patterns (more config; "does not start a record" needs none).

---

## 7. Drain3 for template mining (2026-12-01)

**How Drain works:** every message is first masked (known variables become `<IP>`, `<NUM>`, ...), then tokenised. A fixed-depth tree routes it by token count, then by its first `depth - 2` tokens. In that leaf it is compared with each existing template, where similarity is the share of positions holding identical tokens. If the best similarity reaches `sim_th`, the message joins that template and positions that differ become `<*>`; otherwise it starts a new template. It is one pass and online, which `watch` needs.

**Chosen:** Drain3 0.9.11 with config-driven masking (`BLK`, `UUID`, `IP`, `HEX`, `PATH`, `NUM`), `sim_th` 0.4, depth 4. Miner state is exported as bytes for the model artifact (Week 2).

**Why:** Drain was among the most accurate and fastest parsers in the LogPAI benchmark (Zhu et al., ICSE-SEIP 2019), and it works online. Drain3 adds masking and persistence. Masking known variables first makes templates both more stable and readable.

**Alternatives:** Spell, IPLoM, LogMine, AEL (offline, or slower and less accurate in that benchmark); hand-written regex templates (manual work per log source); LLM-based parsing (slow, costly and non-deterministic; stretch goal at most).

**Gotchas found:** with a persistence handler attached, Drain3 re-serialises its entire state every time a template is created or changes, so the handler is detached and state is exported explicitly. Drain3 is unmaintained since 2022 and pins `jsonpickle==1.5.1` / `cachetools==4.2.1`; it works on Python 3.11 to 3.14. Restoring state runs jsonpickle, which can build arbitrary objects, so only load state you produced.

---

## 8. Datasets: LogHub HDFS_v1 and BGL (2026-12-01)

**Chosen:** the full datasets from LogHub's Zenodo record 8196385, MD5-pinned and extracted under `data/` (gitignored). Small samples are committed to `tests/data/`: whole sessions of 100 HDFS blocks (80 normal, 20 anomalous) with their labels, and 2,000 contiguous BGL lines around the first anomaly.

**Why HDFS uses sessions and BGL uses time windows:** the labels come at different granularity. HDFS is labelled per block: a block's lifecycle (allocate, write, replicate, delete) is the unit, so a session is every line mentioning one `block_id`. BGL is labelled per line and has no natural session key, so it is cut into time windows, and a window counts as anomalous if any of its lines is labelled.

**Why whole-session samples:** a block's lines are spread over hours of log, so a prefix of HDFS.log would cut most sessions short.

---

## 9. Parsing the full datasets: speed and sanity checks (2026-12-01)

Measured with `logpulse parse` on the full files (Windows 11, Python 3.14, one process):

| Dataset | Lines | Templates | Malformed | Time | Throughput |
|---|---|---|---|---|---|
| HDFS_v1 | 11,175,629 | 45 | 0 | 484 s | 23,100 lines/s |
| BGL | 4,747,963 | 1,125 | 10 (first run: 316) | 276 s | 17,200 lines/s |

**Sanity checks:** HDFS's 45 templates are close to the 48 in LogHub's hand-labelled template list, and `BLOCK* NameSystem.allocateBlock` occurs exactly 575,061 times, once per block, which suggests masking and clustering behave.

**The malformed counter found a bug:** 306 real BGL lines (FATAL `Kill job ... timed out`) omit the repeated node field and were being skipped. The BGL regex now treats that field as optional and anchors on the type field (`RAS` or `NULL`); the remaining 10 rejected lines are genuinely corrupted (free text where a field should be).

**Consequence:** a full HDFS pass takes about 8 minutes in pure Python, so benchmarks cache the parsed windows instead of re-parsing on every run. Parallelising Drain3 is not straightforward (its tree depends on message order) and not worth it for a batch job that runs a handful of times.

---

## 10. One streaming windowing engine (2026-12-01)

**Chosen:** `time_windows` buckets events into epoch-aligned steps and builds each window from `size / step` consecutive buckets, emitting it as soon as no later event can fall into it. Fixed windows are the special case `step == size`. Empty windows are skipped, and long gaps cost nothing (no loop over empty steps). `session_windows` groups by every id the session regex finds in a message, so a line naming two blocks counts in both, and emits sessions when the input ends.

**Why:** the same generator serves batch `analyze` (the file just ends) and live `watch` (it never does), so the two can't drift apart. Memory holds only the buckets one window spans. Epoch alignment makes windows reproducible across runs and files.

**Alternatives:** `pandas.resample` / `rolling` (needs the whole file in memory and a second code path for live data); counting-based windows of N lines (meaningless when traffic volume changes, and volume changes are themselves a signal).

**Known limits:** events must be roughly time-ordered; a late event is counted in the current step. Sessions stay in memory until the input ends (fine for HDFS's 575k blocks). For live use, `windows.session_idle_seconds` closes a session once the log's clock is that far past its last line; a session that resumes later comes out as a second window, so it is off by default.

---

## 11. Features: template counts plus window statistics (2026-12-01)

**Chosen:** one column per template seen in the training windows (its count in the window), then `total`, `errors`, `warnings`, `error_ratio`, `warning_ratio`, `unique_templates`, `unseen_templates` (distinct templates the training data never produced) and `burst` (window volume divided by the median of the previous 10 windows, floored at 1). The median rather than the mean, so one spike doesn't inflate the baseline and hide the next one; the floor stops a quiet stretch from turning a handful of events into a huge ratio.

**Why:** the event-count vector is the classic representation for log anomaly detection (Xu et al., SOSP 2009; loglizer): an anomalous HDFS block typically shows a template that normal blocks never show, or misses one they always show. The statistics add signals the risk score also uses, so a detector and the rules see the same window. New templates get no column of their own (the model has no notion of them) but are counted, because "something we've never seen" is itself informative.

**Alternatives:** TF-IDF weighting (mostly matters for the PCA detector; the log scaling in the detectors does a similar job); template sequences for LSTM-style models (DeepLog; out of scope, and needs PyTorch); message embeddings (stretch goal).

---

## 12. Three detectors behind one interface (2026-12-01)

**Chosen:** an abstract `Detector` with `fit / score / calibrate / predict / save / load`, and three implementations selected by name in config:
- **z-score** (statistical baseline): the largest per-feature deviation from the training mean, in standard deviations, after `log1p`. A floor of 0.1 on the standard deviation stops features that never varied in training from producing infinite scores.
- **Isolation Forest**: random trees isolate unusual windows in fewer splits. It needs no distance metric or scaling, handles hundreds of sparse count columns, and trains on 256-row subsamples, so fitting is fast.
- **PCA reconstruction error**: normal windows live near a low-dimensional subspace (here: components explaining 95% of variance after `log1p` and standardisation); the anomaly score is the squared distance from it. This is the method the HDFS dataset was published with (Xu et al., SOSP 2009), so results can be compared with the literature.

Counts are log-scaled first because a jump from 0 to 5 matters more than one from 500 to 505. The threshold is the same for all three: a quantile (default 0.99) of *out-of-fold* scores. The training windows are cut into 5 contiguous blocks, each block is scored by a model fitted on the other four, and the saved model is then fitted on all of them. No labels are needed, in-sample optimism can't lower the threshold, and every training window counts toward the quantile. (The first version held out only the newest 20%: on a small log that was 24 windows, and their 99th percentile was a guess that produced 23% false alarms.)

**Default: PCA (updated 2026-12-01).** Isolation Forest cannot score beyond what it saw: a feature that was constant in training, such as an error template that never fired, offers no split, so a window full of new errors looks ordinary (lone spikes are an `xfail` in the tests). On the full benchmarks it caught 1.4% (BGL) and 1.1% (HDFS) of anomalous windows. PCA flags any departure from the training subspace and had the best F1 on both datasets (see `results/benchmarks.md`). On HDFS the z-score baseline ranks blocks even better (ROC-AUC 0.999 against 0.990), but its threshold catches fewer of them. When all training windows are identical (normal HDFS blocks often are), PCA keeps zero components and scores the squared distance from the mean.

**Known weakness: z-score under out-of-fold calibration.** Templates that only appear in one block of the training period get huge z-scores when that block is held out, so the 99th percentile lands far above every test window (threshold 67.7 standard deviations on BGL; recall 0). Its ROC-AUC (0.856 on BGL) shows the ranking is still informative; it stays as the baseline, not the default.

**Why PCA rather than LOF as the third model:** LOF's model *is* the training set (the artifact grows with the data and scoring needs a nearest-neighbour search over hundreds of thousands of HDFS sessions), and it is less established for this task.

**Alternatives:** One-Class SVM (scales poorly beyond tens of thousands of rows); autoencoders and LSTMs (stretch goals, need PyTorch); a threshold from `contamination` (assumes you know the anomaly rate in advance).

---

## 13. Evaluation protocol (2026-12-01)

**Chosen:** windows in time order; the first 60% form the training period and the rest the test set. Detectors are fitted only on the *normal* windows of the training period (semi-supervised, like training on a period known to be healthy), and the threshold comes from out-of-fold scores on those training windows (#12; rule options in #22). Test labels are used only to compute precision, recall, F1, ROC-AUC and PR-AUC, plus an "oracle F1": the best F1 over all thresholds, picked with the test labels. It is labelled as unreachable and shown only to separate a weak ranking from a badly placed threshold. HDFS: one window per block, labelled by LogHub's block labels. BGL: 60-minute windows every 30 minutes, anomalous if any line in it is labelled. Latency is measured as featurise + score for one window at a time, the path live monitoring takes.

**Why:** a chronological split is what deployment looks like (you train on the past and score the future); a random split leaks future patterns into training. PR-AUC is reported next to ROC-AUC because anomalies are rare in HDFS (about 3% of blocks), where ROC-AUC can look good while precision is poor.

**Caveats, stated in the results:** Drain3 mines templates over the whole file in one unsupervised pass (no labels involved, standard in the LogHub benchmarks). Sliding BGL windows overlap, so the first test window shares 30 minutes with the last training window. Parsed windows are cached under `data/cache/`, keyed by file and parsing config.

**Alternatives:** random or per-session shuffled splits (optimistic); unsupervised training on all windows including anomalies (more realistic for unlabelled production logs, worse numbers; a possible extra row in the table later); best-F1 thresholds picked on the test set (common in papers, but that tunes on the answers).

---

## 14. One model file (2026-12-01)

**Chosen:** `logpulse train` saves one joblib file holding the config used, the Drain3 state, the feature layout, the fitted detector with its threshold, and per-column training means and standard deviations (the baselines that explanations compare against).

**Why:** analysing new logs must reproduce training exactly: same masking, same template ids, same columns. One file can't get half-updated.

**Watch out:** joblib unpickles, which can execute code, so only load model files you created yourself (README limitation). The Drain3 state inside is jsonpickle, with the same caveat.

---

## 15. Supervised failure prediction: interface only (2026-12-01)

**Chosen:** `prediction.FailurePredictor`, a `Protocol` with `fit(features, failed_within_horizon)` and `predict_proba(features)` plus a `horizon`. Nothing implements or calls it.

**Why:** real failure prediction needs labelled incident history ("the service failed at T"), which LogHub doesn't provide in that form. Defining where such a model would plug in, using the same feature matrices, shows the extension path without pretending the current tool predicts failures.

**Update (2026-12-18):** implemented and measured as a study on BGL, whose alert tags serve as failure labels; see #26.

---

## 16. Risk score: six capped, itemised signals (2026-12-01)

**Chosen:** the 0-100 score is the sum of six signals. Each grows linearly up to a saturation value and is capped at its weight. Defaults (all in `config.yaml`):

| Signal | Max points | Full at |
|---|---|---|
| anomaly score | 35 | half at the threshold, full at median + 2 × (threshold − median) |
| error-rate increase over the training baseline | 20 | +25 percentage points |
| critical events | 15 | 3 |
| repeated failures (templates matching `failure_pattern`) | 10 | 10 events; a single failure scores 0 |
| templates never seen in training | 10 | 3 |
| anomalous windows in a row | 10 | 3 |

Levels: LOW < 30 ≤ MODERATE < 60 ≤ HIGH < 80 ≤ CRITICAL. Every point appears in the breakdown with a one-line reason.

**Why:** anyone can recompute a score by hand, and every weight is a config value. The detector score alone has no context: a window of unusual INFO noise far past the threshold would outrank a modest window full of FATALs.

**Alternatives:** a learned scoring model (needs labelled incidents, see #15); detector score only (no context); multiplicative combinations (harder to explain, and one zero signal hides the rest).

---

## 17. Explanations: deviations, context, co-occurrence, rule-based advice (2026-12-01)

**Chosen:** every anomalous or non-LOW window gets:
- the templates that deviate most from the training baseline, including templates never seen in training and expected ones that went missing;
- warning-or-worse events during the window and in the 10 minutes before it, labelled *potential contributing factors*;
- templates that usually occur together with the top ones (Jaccard similarity ≥ 0.5 over training windows, computed at train time and stored in the model);
- the services (process, else host) behind the notable events;
- up to 3 suggestions from regex rules in `config.yaml`. Rules see at most 2,000 characters of a line, so no rule can be slow on a huge line.

**Why:** each piece can be checked against the raw log, and none of it claims causality.

**Alternatives:** SHAP on the detector (explains the model rather than the incident, and is slow for Isolation Forest); LLM summaries (a stretch goal: not deterministic, and needs a network or a local model).

---

## 18. Reports: one result model, three renderers (2026-12-01)

**Chosen:** `analyze` builds an `AnalysisResult` (pydantic). `report` writes it as JSON (the model dump), Markdown, or one self-contained HTML file (Jinja2 with autoescaping, and an inline SVG risk timeline with level bands: no JavaScript, no external assets). Past 300 windows, the timeline groups neighbours and each bar shows its group's peak, so short spikes stay visible.

**Why:** the CLI table, CI (`--output json`, `--fail-on`) and the report all read the same object, so they can't disagree. A static HTML file can be attached to a ticket and opened offline.

**Alternatives:** Plotly or Chart.js (a dependency or a CDN, and interactive charts aren't needed for one timeline); PDF (needs a renderer dependency).

---

## 19. Live watching: polling, not file-system events (2026-12-01)

**Chosen:** `watch` polls the file (a `stat` call while idle, every second by default). It reopens the file after rotation (device or inode change) or truncation (size shrinks), and feeds lines through the same parser, Drain3 state and windowing as `analyze`. It alerts at HIGH and above, holding back repeats about the same leading template for 300 s.

**Why:** polling works the same on Windows, Linux and macOS without a new dependency (`watchdog`), and a second of latency doesn't matter next to 5-minute windows. The file is opened only to read, so writers on Windows can still rotate it.

**Limits** are listed in the README.

---

## 20. Hardening after an independent review (2026-12-01)

An independent review of the week 1-3 code found bugs that were then reproduced and fixed, each with a regression test:
- **Crashes on input:** an HTTP status of `²` (`isdigit()` but not `int()`-able) now falls back to keywords. Control characters (terminal escape sequences) and lone surrogates in log text become U+FFFD. Output streams use `errors="replace"`, so characters the console can't encode don't crash the CLI.
- **Slow input:** trailing whitespace made Drain3's parameter regex backtrack exponentially, so lines are now stripped. The database-timeout rule was quadratic on long lines, so it is now anchored and recommendation rules see at most 2,000 characters.
- **Wrong results:** `took 5.` and `peer 10.0.0.1.` (a number or IP ending a sentence) were not masked. A single future-dated timestamp swallowed every later event into one window: a jump back of more than max(window, 1 hour) now restarts windowing. Custom formats named like a built-in now replace it in detection too. More level names are understood (`Information`, pino's numeric levels).
- **Security:** `analyze`, `report` and `watch` require `--model-path`. Models are pickles, so one is never loaded implicitly from the current directory.
- **Config:** `default_year` must have four digits, and a custom `timestamp_format` is checked when the config loads instead of silently yielding no timestamps.

---

## 21. Real-data validation of analyze, report and watch (2026-12-06)

**Done:** default-settings models trained on the first 60% of BGL (2.8M lines, incidents included) and of the first 3M HDFS lines, then `analyze` and `report` run on the rest. Ground truth came from LogHub's labels: a BGL window counts as labelled if any of its lines is, and an HDFS session if its block is.

**Findings:**
- **BGL, risk score vs labels:** risk ≥ MODERATE had precision 0.62, recall 0.79, F1 0.70. The detector's own alarm had F1 0.02, because it was trained on data containing the incidents. The transparent rules do most of the work, which supports making the score from several signals (#16) rather than from the detector alone. With 60-minute windows every 30 minutes the picture is the same: F1 0.72 (precision 0.73, recall 0.70).
- **HDFS sessions on a slice:** every one of the 34,175 blocks that crossed the cut between training and analysis lines was flagged, while only 0.6% of the blocks starting after it were. Half-sessions look anomalous, and their counterparts at the end of the training slice inflate the threshold. Not a code bug, but a limit of session mode: now in the README.
- **HDFS with time windows:** all 226 five-minute windows of the analysis slice were LOW and not anomalous, and all 226 contain lines of some anomalous block. HDFS is busy enough that a few bad blocks among thousands per window barely change its template counts, so HDFS needs session mode (the benchmark setting) and labels can't be judged per time window there.
- **Fixed:** in session mode, "anomalous windows in a row" chained unrelated blocks, since sessions are ordered by first appearance, not by time: that signal is now always 0 for sessions. The top-windows lists in the CLI and the reports showed the same incident several times through overlapping sliding windows: they now list distinct stretches of time. Identical contributing-factor messages (four copies of `idoproxy communication failure: socket closed` in one second) are collapsed into one with a count.
- **watch, live:** replaying 60,000 BGL lines (2.6 days of log) into a growing file at about 6,000 lines/s, `watch` alerted HIGH at 00:18 and CRITICAL at 00:24 on the 2005-11-29 incident, whose riskiest window `analyze` places at 00:30-00:35. It starts at the end of the file, like `tail -f`, so lines written while the model loads are not read (use `--from-start`). Two CRITICAL alerts a minute apart for one incident showed that the cooldown key (the leading template) can change between windows of the same incident: a candidate for a coarser key.
- **Scale:** 1.9M BGL lines took about 3.5 minutes to analyse and 1M HDFS lines about 2.7 minutes. HTML reports stay under 200 KB at 99k windows; JSON output lists every window (230 MB at 99k sessions) and is documented as such rather than trimmed.

---

## 22. Detector study: no burst for sessions, MAD threshold opt-in (2026-12-06)

**Question:** why does z-score never alarm on BGL, why does Isolation Forest collapse on HDFS, and can a label-free threshold close the gap to the oracle F1?

**Method:** feature, calibration and threshold-rule variants are compared on a validation split inside the training period (fit on its first 75%, measure on its last 25%). Test metrics are recorded but never used to choose. Details and tables: [detector-study.md](detector-study.md).

**Chosen:**
- **No burst feature for sessions** (default). Each session's predecessors are unrelated blocks. Dropping the feature raised validation F1 on HDFS (0.498 to 0.563). The re-run benchmark moved PCA from F1 0.587 to 0.672 and PR-AUC from 0.764 to 0.929. Time windows are unchanged.
- **`threshold_mads`** (opt-in): median + k·MAD of out-of-fold scores. It beat the 0.99 quantile on validation for PCA on both datasets and makes z-score alarm on BGL.

**Rejected as default: the MAD threshold.** It halves alarm precision on BGL (1.00 to 0.61) and doubled false alarms on the synthetic test log. A quantile also means something an operator can check ("about 1% of normal windows alarm"), and the best k differed between datasets (5 vs 10).

**Finding:** Isolation Forest's HDFS ranking depends on the data it is fitted on, not on the seed:
- ROC-AUC is 0.87 when it is fitted on all normal training sessions, against 0.97-0.99 on the oldest 80%.
- Half of the older normal sessions contain a WARN template that never appears in the newest 20% or in the test period.

After the burst change, its HDFS F1 is 0.000 (from 0.019). It stays available, but it is not recommended.

---

## 23. Second independent bug hunt (2026-12-06)

**Done:** a report-only review of week 4 found nine issues. Each was reproduced, fixed and covered by a test (CHANGELOG, Fixed). The ones that change behaviour:
- **Run length.** "Anomalous windows in a row" is now measured in non-overlapping window lengths and resets at a gap. One burst used to count as up to five windows in a row with 1-minute sliding steps.
- **Notable events.** The events kept per window favour severity, so a flood of warnings can't hide a later CRITICAL event.
- **Tolerance.** Thresholds get a 1e-9 relative tolerance, so rounding noise no longer flags identical windows.
- **No timestamps.** A log with no timestamps is an error (exit 2), not a clean result.

**Re-checked:** the BGL risk-score validation (#21) gives the same numbers after these changes: risk ≥ MODERATE F1 0.695 on 5-minute windows and 0.717 on hourly ones. The HDFS session-slice artifact is unchanged too (34,176 cut-crossing blocks flagged).

## 24. Hardening watch and session windows (2026-12-11)

**Rotation:** when the watched path's `st_dev`/`st_ino` change, the old file is looked up by that identity in the same directory and read to its end before the new file. Lines written between the last poll and the rename used to be lost. **Rejected:** keeping the old file open (tail -F style), because Windows refuses to rename an open file and would break the writer's rotation.

**Truncation:** the first 1 KB read is kept as a fingerprint; if the file's head no longer matches, it was truncated and regrown within one poll, which the size check alone misses. Filebeat fingerprints files the same way.

**Alert cooldowns:** expired keys are pruned whenever the table doubles: O(1) amortised, and the table stays within twice the keys active in one cooldown. Forgetting an expired key changes nothing, since it would be let through anyway.

**Session idle timeout:** `windows.session_idle_seconds` closes a session once the log's latest timestamp is that far past the session's last line. It bounds memory and lets `watch` score session models. Off by default: a block that resumes after the timeout becomes a second window, which would change the benchmark.

## 25. MLOps: model cards, MLflow tracking, a CI quality gate (2026-12-11)

**Chosen:**
- **Model card** (`model.json` beside the model): hashes of the model and the training log, version, git commit, config. The provenance needs no new dependency, and it can be read without unpickling.
- **MLflow** for `benchmark --track`, optional and imported only with `--track`, so the CLI stays light. It is installed separately, not as an extra: drain3 0.9.11 pins `cachetools==4.2.1`, MLflow needs `cachetools>=5`, so pip rejects them together. Installed afterwards, pip only warns, and drain3 works with cachetools 7 (it uses only its stable `LRUCache`); the quality gate runs exactly that setup. Alternatives: vendoring or forking drain3 (more to maintain), or an MLflow old enough for cachetools 4 (no Python 3.14 support). One run per detector, so the UI compares detectors side by side. Local store only; no server.
- **Quality gate:** CI benchmarks the committed HDFS sample and compares it with `results/ci-baseline.json`. The sample run is deterministic (seeded Isolation Forest, fixed data), so the tolerance can be small (0.01); one missed session costs 0.059 recall.

**Rejected:** DVC (the datasets are pinned by MD5 in `scripts/download_data.py` and hashed per run, which covers versioning here); an MLflow model registry and serving (LogPulse is a CLI that loads a local file); gating on the full datasets in CI (11M lines, too slow for every push).

**Limits:** the gate's sample is small, so it catches breakage, not small accuracy changes. The baseline was recorded on Windows; the gate runs on Ubuntu, and the tolerance absorbs float differences across platforms.

---

## 26. Failure prediction: built and measured as a study, not shipped (2026-12-18)

**Question:** can the logs warn before a failure starts? #15 left only an interface. BGL has timestamped labels (lines the administrators tagged as alerts), so the question can be tested there. Details and tables: [prediction-study.md](prediction-study.md).

**Chosen:**
- **The task.** BGL is cut into 10-minute windows, and a window fails if it holds a tagged line. The target is a failure starting within 1, 6 or 12 hours after the window ends. The headline question only scores windows with no failure in the past hour, so that a correct answer is a warning and not the observation that something is already failing.
- **Features.** LogPulse's own window features plus their sums over the past hour. No new feature code, so a result says something about the features the product already has.
- **Model.** `HistGradientBoostingClassifier` with balanced class weights, behind the existing `FailurePredictor` protocol (`prediction.GradientBoostingPredictor`). No new dependency.
- **Evaluation.**
  - Split by time: fit on 45%, threshold on 15% (the supervised model may use labels to choose its threshold, just not the test labels), test on 40%.
  - Compared against simple scorers: the PCA anomaly score, errors in the past hour, and "failing now".
  - Reported per new failure as well: warned or not, the lead time, and false alarms per day. "Warned before 187 of 189" means nothing without the false-alarm rate next to it.
- **A study, not a feature.** It lives in `scripts/prediction_study.py`, like the demo, rather than in a CLI command, because a command would suggest the tool predicts failures.

**Result:** no useful warning signal.
- One hour ahead on quiet windows: ROC-AUC 0.517, and precision 0.102 against a 0.097 base rate.
- At 6 and 12 hours, failures follow most windows, so the best-F1 threshold degenerates into "always warn". At those horizons, ROC-AUC stays at 0.51-0.60 for every scorer. The highest anywhere is 0.628.
- The only scorer with some lift is "errors in the last hour" across all windows, one hour ahead (precision 0.232 vs base 0.127), because failures cluster. The model doesn't beat it.

**Check:** the same script on a synthetic log with a planted warning sign, 20-40 minutes before each failure, warns before nearly every failure with no false alarms (`tests/test_prediction_study.py`). So the pipeline can find a signal that is there.

**Alternatives:**
- Random or overlapping train/test splits: these leak the future and give flattering numbers.
- Window-level F1 only: it hides the "always warn" degeneration.
- A sequence model (LSTM): it would need PyTorch, which the brief rules out before the stretch goals, and the tree model's near-chance result suggests the signal isn't there to model.
- HDFS: its labels are per block, with no failure times to predict.

---

## 27. Risk-score ablation: keep both the detector and the rules (2026-12-30)

**Question:** #21 found that the rules do most of the work on BGL. Does the detector add anything to the risk score? Details and tables: [ablation-study.md](ablation-study.md).

**Method:** leave out each signal's points in turn and re-measure, on BGL and HDFS, with models trained on everything and on healthy windows only. PR-AUC is reported next to F1, because removing points also makes a fixed cut-off harder to reach.

**Result:**
- BGL: the detector adds nothing measurable (F1 0.695 with it, 0.714 without; 95% interval of the change -0.003 to +0.055).
- HDFS, healthy training log: the detector is everything (F1 0.622 with it, 0.000 without).
- HDFS, incidents in the training log: nothing works (F1 0.011).

**Chosen:** keep all six signals and their weights. The two halves cover different kinds of log.

**Rejected:** re-weighting or dropping signals (repeated failures and windows in a row never helped). That would be tuning on test data, on two datasets that disagree.
