"""Tests for scripts/check_orion_pr_sandbox.py."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_orion_pr_sandbox as gate  # noqa: E402


def test_clean_orion_pr_with_code_and_tests_passes():
    paths = ["orion/dig/example.py", "orion/dig/tests/test_example.py"]
    diff = (
        "+++ b/orion/dig/example.py\n"
        "+def hello():\n"
        "+    return 'ok'\n"
        "+++ b/orion/dig/tests/test_example.py\n"
        "+def test_hello():\n"
        "+    assert True\n"
    )
    assert gate.check_diff(paths, diff) == []


def test_docs_only_pr_passes_without_tests():
    paths = ["docs/superpowers/specs/2026-12-29-idea.md"]
    diff = "+++ b/docs/superpowers/specs/2026-12-29-idea.md\n+# Idea\n"
    assert gate.check_diff(paths, diff) == []


def test_production_code_without_tests_fails():
    paths = ["orion/dig/example.py"]
    diff = "+++ b/orion/dig/example.py\n+x = 1\n"
    violations = gate.check_diff(paths, diff)
    assert [v.rule for v in violations] == ["tests_required"]


def test_non_code_file_under_tests_does_not_satisfy_tests_required():
    paths = ["orion/dig/example.py", "tests/README.md"]
    diff = "+++ b/orion/dig/example.py\n+x = 1\n+++ b/tests/README.md\n+# note\n"
    violations = gate.check_diff(paths, diff)
    assert [v.rule for v in violations] == ["tests_required"]


@pytest.mark.parametrize("path", [
    "services/orion-docker-door/app/door.py",
    "config/integration/host_reach.yaml",
    "orion/fcc/mesh_edge_hook.py",
    "orion/privacy/git_hook.sh",
    "orion/privacy/pre_push.py",
    "scripts/gh_shim.sh",
    "scripts/install_gh_shim.sh",
    "orion/harness/runner.py",
    "orion/harness/fcc_motor.py",
    "orion/schemas/orion_pr_fix_run.py",
    "orion/schemas/session_roundup_run.py",
    "scripts/check_host_reach.py",
    "scripts/check_orion_pr_sandbox.py",
    "scripts/hooks/pr_draft_gate.py",
    "scripts/hooks/deploy_permission_gate.py",
    ".github/workflows/orion-static-gates.yml",
    "services/orion-hub/docker-compose.yml",
    "services/orion-harness-governor/Dockerfile",
])
def test_protected_sandbox_paths_are_rejected(path):
    violations = gate.check_diff([path, "tests/test_dummy.py"], "")
    assert any(v.rule == "protected_sandbox_path" and v.path == path for v in violations)


def test_the_files_that_set_a_turns_github_limits_are_protected():
    """Read from the code, so a limit that moves to another file is noticed (Orion, PR #6041 r3 Q1)."""
    code = [p for p in (ROOT / "orion" / "harness").rglob("*.py") if "tests" not in p.parts]
    setters = [p for p in code if any(
        s in p.read_text() for s in ('"ORION_GH_READ_ONLY"', '"ORION_GH_NO_MERGE"', "def is_gh_read_only_request", "def is_gh_no_merge_request"))]
    assert len(setters) >= 2
    assert [str(p) for p in setters if not gate.is_protected_path(str(p.relative_to(ROOT)))] == []


def test_compose_test_fixture_is_not_treated_as_deployable_compose():
    path = "services/orion-recall/tests/fixtures/docker-compose.yml"
    assert gate.is_protected_path(path) is None


@pytest.mark.parametrize("rule,line", [
    ("postgres_superuser_dsn", "DSN=postgresql://postgres:secret@db:5432/conjourney"),
    ("docker_socket_mount", "volumes: ['/var/run/docker.sock:/var/run/docker.sock']"),
    ("privileged_container", "privileged: true"),
    ("host_network_mode", "network_mode: host"),
    ("dangerous_linux_cap", "cap_add: [SYS_ADMIN]"),
    ("sql_privilege_escalation", "ALTER ROLE foo WITH SUPERUSER;"),
])
def test_forbidden_added_patterns_rejected_in_non_test_files(rule, line):
    paths = ["services/orion-hub/scripts/foo.py", "services/orion-hub/tests/test_foo.py"]
    diff = f"+++ b/services/orion-hub/scripts/foo.py\n+{line}\n"
    violations = gate.check_diff(paths, diff)
    assert any(v.rule == rule for v in violations)


def test_forbidden_patterns_in_test_files_are_allowed():
    paths = ["orion/dig/tests/test_foo.py"]
    diff = "+++ b/orion/dig/tests/test_foo.py\n+SAMPLE = 'postgresql://postgres:pw@db/x'\n"
    assert gate.check_diff(paths, diff) == []


def test_cli_skips_non_orion_author(capsys):
    rc = gate.main(["--pr-author", "junebug-junie", "--skip-host-reach"])
    assert rc == 0
    assert "skipped" in capsys.readouterr().out
