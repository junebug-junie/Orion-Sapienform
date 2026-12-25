"""A CI job fails when its steps leave a file in the checkout (.github/actions/clean-checkout-check).

2026-12-24: a unit test wrote a stub into the checkout, and that file stopped a 38-service deploy.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
ACTION = ROOT / ".github" / "actions" / "clean-checkout-check"
SETUP = "./.github/actions/setup-orion-python"
GUARD = "./.github/actions/clean-checkout-check"
# Not `playwright install`: that only fetches a browser.
RUNS_TESTS = re.compile(
    r"\bpytest\b|\bunittest\b|\bnode --test\b|\b(?:npm|pnpm|yarn) (?:run )?test\b"
    r"|\bplaywright test\b|\b(?:vitest|jest|bats|tox|nox)\b|\b(?:go|cargo) test\b|\brun_tests?\b"
)


def _check(repo: Path, state: Path, **env: str) -> subprocess.CompletedProcess[str]:
    base = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "STATE_"))}
    return subprocess.run(
        ["node", str(ACTION / "check.js")], capture_output=True, text=True, timeout=60, cwd=repo.parent,
        env={**base, "GITHUB_WORKSPACE": str(repo), "GITHUB_STATE": str(state), **env},
    )


@pytest.fixture
def job(tmp_path: Path):
    """A checkout with one file that was already loose before the tests, and what `main` saved about it."""
    repo, state = tmp_path / "repo", tmp_path / "state"
    repo.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "ci@example.invalid"], ["config", "user.name", "ci"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    (repo / "kept.txt").write_text("a\n")
    (repo / ".gitignore").write_text("cache/\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "x"], cwd=repo, check=True)
    (repo / "before.txt").write_text("loose before the job\n")
    assert _check(repo, state).returncode == 0
    name, value = state.read_text().rstrip("\n").split("=", 1)
    assert name == "before" and json.loads(value) == ["?? before.txt"]
    return repo, lambda: _check(repo, state, STATE_before=value)


def test_a_clean_job_passes(job) -> None:
    repo, post = job
    (repo / "cache").mkdir()
    (repo / "cache" / "x").write_text("ignored\n")
    done = post()
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_new_file_fails_the_job_and_is_named(job) -> None:
    repo, post = job
    (repo / "new dir").mkdir()
    (repo / "new dir" / "stub.json").write_text("{}\n")
    done = post()
    assert done.returncode == 1
    assert "::error::" in done.stdout and "new dir/stub.json" in done.stdout and "before.txt" not in done.stdout


def test_a_changed_tracked_file_fails_the_job(job) -> None:
    repo, post = job
    (repo / "kept.txt").write_text("b\n")
    done = post()
    assert done.returncode == 1 and "kept.txt" in done.stdout


def test_a_failed_git_status_fails_the_job(tmp_path: Path) -> None:
    assert _check(tmp_path / "nowhere", tmp_path / "state").returncode != 0


def test_the_ways_to_run_tests_are_known() -> None:
    for command in ("python -m pytest x -q", "python -m unittest discover -s x", "node --test a.js", "npm test",
                    "npx playwright test", "npx vitest run", "bats x.bats", "go test ./..."):
        assert RUNS_TESTS.search(command), command
    for command in ("python -m playwright install --with-deps", "arduino-cli compile x", "python3 scripts/gate.py"):
        assert not RUNS_TESTS.search(command), command


def test_the_check_runs_before_and_after_every_job_that_runs_tests() -> None:
    runs = yaml.safe_load((ACTION / "action.yml").read_text())["runs"]
    assert runs["main"] == runs["post"] == "check.js"
    steps = yaml.safe_load((ROOT / SETUP / "action.yml").read_text())["runs"]["steps"]
    assert [s.get("if") for s in steps if s.get("uses") == GUARD] == [None]

    without, early, seen = [], [], 0
    for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        for name, spec in (yaml.safe_load(path.read_text()).get("jobs") or {}).items():
            steps = spec.get("steps") or []
            tests = [i for i, s in enumerate(steps) if RUNS_TESTS.search(str(s.get("run", "")))]
            setup = [i for i, s in enumerate(steps) if s.get("uses") in (SETUP, GUARD) and "if" not in s]
            seen += bool(tests)
            if tests and not (setup and setup[0] < tests[0]):
                without.append(f"{path.name}: {name}")
            if setup and any("actions/checkout@" not in str(s.get("uses")) for s in steps[:setup[0]]):
                early.append(f"{path.name}: {name}")
    assert seen > 100
    assert not without, f"these jobs run tests before, or without, {SETUP}: {without}"
    # What a step writes before the setup counts as already there. This one only runs git fetch.
    assert early == ["session-threads-tests.yml: session-threads"], f"put {SETUP} right after the checkout: {early}"
