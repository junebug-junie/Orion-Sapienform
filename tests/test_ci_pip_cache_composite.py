"""CI Python jobs restore a pip cache only for paths they really install.

See docs/superpowers/specs/2026-12-09-ci-pip-cache-composite-design.md.
The first cut keyed missing files and saved ~10 GB from a pull request.
This gate is the correction.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from scripts.check_ci_pip_cache import (
    align_workflow_text,
    check_repo,
    check_workflow_text,
)
from scripts.ci_pip_cache_key import CacheKeyError, compute_key

ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / ".github" / "actions" / "setup-orion-python" / "action.yml"
SAVE = ROOT / ".github" / "actions" / "save-orion-pip-cache" / "action.yml"


def test_setup_action_restores_and_does_not_turn_on_setup_python_cache():
    doc = yaml.safe_load(SETUP.read_text(encoding="utf-8"))
    steps = doc["runs"]["steps"]
    python_steps = [s for s in steps if str(s.get("uses", "")).startswith("actions/setup-python@")]
    assert len(python_steps) == 1
    assert "cache" not in (python_steps[0].get("with") or {})
    restore = [s for s in steps if str(s.get("uses", "")).startswith("actions/cache/restore@")]
    assert restore and restore[0]["with"]["path"] == "~/.cache/pip"
    assert "restore-keys" not in restore[0]["with"]


def test_save_action_skips_pull_request_and_saves_only_on_a_miss():
    text = SAVE.read_text(encoding="utf-8")
    assert "github.event_name != 'pull_request'" in text
    doc = yaml.safe_load(text)
    steps = doc["runs"]["steps"]
    save_steps = [s for s in steps if str(s.get("uses", "")).startswith("actions/cache/save@")]
    assert len(save_steps) == 1
    assert save_steps[0].get("continue-on-error") is True
    assert "cache-hit" in str(save_steps[0].get("if"))


def test_repo_workflows_match_the_pip_cache_gate():
    errors = check_repo(ROOT)
    assert not errors, "\n".join(errors)


def test_key_changes_when_a_requirement_file_changes(tmp_path: Path):
    import os

    req = tmp_path / "requirements.txt"
    req.write_text("pytest==8\n", encoding="utf-8")
    prev = os.getcwd()
    os.chdir(tmp_path)
    try:
        first, _prefix = compute_key(
            ["requirements.txt"],
            python_version="3.12",
            runner_os="Linux",
            runner_arch="X64",
        )
        req.write_text("pytest==9\n", encoding="utf-8")
        second, _prefix = compute_key(
            ["requirements.txt"],
            python_version="3.12",
            runner_os="Linux",
            runner_arch="X64",
        )
    finally:
        os.chdir(prev)
    assert first != second
    assert first.startswith("orion-pip-v1-Linux-X64-py3.12-")


def test_missing_cache_path_fails(tmp_path: Path):
    import os
    prev = os.getcwd()
    os.chdir(tmp_path)
    try:
        try:
            compute_key(
                ["requirements.txt"],
                python_version="3.12",
                runner_os="Linux",
                runner_arch="X64",
            )
        except CacheKeyError as exc:
            assert "requirements.txt" in str(exc.code)
        else:
            raise AssertionError("missing path should fail the key step")
    finally:
        os.chdir(prev)


_DEMO = """\
name: demo
on: pull_request
jobs:
  bio:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: ./.github/actions/setup-orion-python
        with:
          python-version: "3.12"
          cache-dependency-path: requirements.txt
      - name: Collector
        working-directory: services/orion-biometrics
        run: pip install -r requirements.txt
  fat:
    runs-on: ubuntu-latest
    steps:
      - uses: ./.github/actions/setup-orion-python
        with:
          python-version: "3.12"
          cache-dependency-path: requirements-dev.txt
      - run: pip install torch --index-url https://download.pytorch.org/whl/cpu
  inline:
    runs-on: ubuntu-latest
    steps:
      - uses: ./.github/actions/setup-orion-python
        with:
          python-version: "3.11"
          cache-dependency-path: requirements-dev.txt
      - run: pip install pytest pydantic
"""


def test_align_fixes_working_directory_fat_wheels_and_inline_pins(tmp_path: Path):
    workflow = Path(".github/workflows/demo.yml")
    bio = tmp_path / "services" / "orion-biometrics"
    bio.mkdir(parents=True)
    (bio / "requirements.txt").write_text("fastapi==0.115.9\n", encoding="utf-8")
    (tmp_path / "requirements-dev.txt").write_text("pytest==8\n", encoding="utf-8")
    rel = workflow.as_posix()
    aligned = align_workflow_text(_DEMO, rel, tmp_path)
    assert "cache-dependency-path: requirements.txt\n" not in aligned
    assert "services/orion-biometrics/requirements.txt" in aligned
    assert 'cache: "off"' in aligned
    # The inline job must not keep the requirements-dev.txt key it does not install.
    inline = aligned.split("inline:", 1)[1]
    assert "requirements-dev.txt" not in inline
    assert rel in inline
    assert 'python-version: "3.11"' in inline
    assert "github.event_name != 'pull_request'" in aligned
    again = align_workflow_text(aligned, rel, tmp_path)
    assert again == aligned
    dest = tmp_path / workflow
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(aligned, encoding="utf-8")
    assert check_workflow_text(aligned, rel, tmp_path) == []


def test_name_before_uses_still_counts_as_a_direct_setup_python(tmp_path: Path):
    text = """\
name: demo
on: pull_request
jobs:
  hidden:
    runs-on: ubuntu-latest
    steps:
      - name: Setup
        uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install pytest
"""
    errors = check_workflow_text(text, ".github/workflows/demo.yml", tmp_path)
    assert any("setup-python" in err for err in errors)
