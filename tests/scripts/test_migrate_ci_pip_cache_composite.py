"""Migrator rewrite rules for the CI pip-cache composite."""
from __future__ import annotations

from scripts.migrate_ci_pip_cache_composite import migrate_text


def test_migrate_captures_multiple_dash_r_on_one_pip_line():
    sample = """
jobs:
  hub:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: |
          grep -v '^faster-whisper' services/orion-hub/requirements.txt > /tmp/hub-requirements.txt
          python -m pip install -r /tmp/hub-requirements.txt -r requirements-dev.txt \\
            "fakeredis>=2"
"""
    out, count = migrate_text(sample)
    assert count == 1
    assert "actions/setup-python@" not in out
    assert "./.github/actions/setup-orion-python" in out
    assert "services/orion-hub/requirements.txt" in out
    assert "requirements-dev.txt" in out


def test_migrate_preserves_non_default_python_version():
    sample = """
jobs:
  x:
    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r services/orion-retro/requirements.txt
"""
    out, count = migrate_text(sample)
    assert count == 1
    assert 'python-version: "3.11"' in out
    assert "services/orion-retro/requirements.txt" in out


def test_migrate_is_idempotent_when_already_composite_only():
    sample = """
jobs:
  x:
    steps:
      - uses: ./.github/actions/setup-orion-python
        with:
          python-version: "3.12"
          cache-dependency-path: requirements-dev.txt
"""
    out, count = migrate_text(sample)
    assert count == 0
    assert out == sample
