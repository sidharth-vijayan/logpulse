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

**Alternatives:** flat layout (tests can silently import uninstalled code); setuptools (works, but needs extra config to ship non-Python files such as report templates); pytest-cov (a wrapper around `coverage`: one more dependency, no new capability); pandas-stubs / types-PyYAML (stub packages for code that barely touches those APIs; untyped libraries get `ignore_missing_imports` instead, and our side of every boundary is typed).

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
