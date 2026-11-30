# LogPulse

Local-first CLI for log anomaly detection with explainable, rule-based risk scores.

> Work in progress: see [CHANGELOG.md](CHANGELOG.md) for what works today.

## Development

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; elsewhere: source .venv/bin/activate
pip install -e ".[dev]"

ruff check . && ruff format --check .
mypy
coverage run -m pytest && coverage report
```
