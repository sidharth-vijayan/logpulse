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
