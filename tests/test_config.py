import re
from pathlib import Path

import pytest

from logpulse.config import Config, ConfigError, load_config

ROOT = Path(__file__).resolve().parent.parent


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_no_file_means_defaults() -> None:
    assert load_config(None) == Config()


def test_repo_config_yaml_matches_code_defaults() -> None:
    # config.yaml documents the defaults; this keeps the two from drifting apart.
    assert load_config(ROOT / "config.yaml") == Config()


def test_empty_file_means_defaults(tmp_path: Path) -> None:
    assert load_config(write(tmp_path, "")) == Config()


def test_partial_file_keeps_other_defaults(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, "parsing:\n  drain:\n    sim_th: 0.5\n"))
    assert config.parsing.drain.sim_th == 0.5
    assert config.parsing.drain.depth == Config().parsing.drain.depth
    assert config.parsing.masking == Config().parsing.masking


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("parsing:\n  detect_lines: 10\n", "parsing.detect_lines: Extra inputs are not permitted"),
        ("parsing:\n  drain:\n    sim_th: 1.5\n", "parsing.drain.sim_th"),
        ("parsing:\n  masking:\n    - {mask: X, pattern: '('}\n", "invalid regex"),
        (
            "parsing:\n  custom_formats:\n    - {name: x, pattern: '^(?P<msg>.*)$'}\n",
            "(?P<message>...)",
        ),
        (
            "parsing:\n  custom_formats:\n    - {name: x, pattern: '^(?P<message>.*)$', timestamp_format: '%Q'}\n",
            "invalid timestamp_format '%Q'",
        ),
        ("parsing:\n  default_year: 26\n", "parsing.default_year"),
        ("- just\n- a list\n", "top level must be a mapping"),
        ("parsing: [unclosed\n", "cannot read"),
    ],
)
def test_invalid_config_fails_with_readable_message(
    tmp_path: Path, text: str, expected: str
) -> None:
    with pytest.raises(ConfigError, match=re.escape(expected)):
        load_config(write(tmp_path, text))


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")
