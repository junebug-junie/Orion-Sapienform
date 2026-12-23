from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import check_service_env_compose_parity as parity  # noqa: E402


def _make_service(tmp_path: Path, *, env_example: str, compose: str) -> Path:
    services_dir = tmp_path / "services"
    svc = services_dir / "orion-fake"
    svc.mkdir(parents=True)
    (svc / ".env_example").write_text(env_example, encoding="utf-8")
    (svc / "docker-compose.yml").write_text(compose, encoding="utf-8")
    return services_dir


def test_read_env_example_keys_ignores_comments_and_blanks():
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".env_example", delete=False) as f:
        f.write("# comment\n\nFOO=bar\nBAZ=\n# another comment\nQUX=1\n")
        path = Path(f.name)
    try:
        assert parity._read_env_example_keys(path) == ["FOO", "BAZ", "QUX"]
    finally:
        path.unlink()


def test_compose_env_keys_matches_list_items():
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
        f.write(
            "services:\n"
            "  fake:\n"
            "    environment:\n"
            "      - FOO=${FOO}\n"
            "      - BAZ=${BAZ:-}\n"
        )
        path = Path(f.name)
    try:
        keys, has_env_file = parity._read_compose_env_keys(path, "orion-fake")
        assert keys == {"FOO", "BAZ"}
        assert has_env_file is False
    finally:
        path.unlink()


def test_compose_env_keys_matches_mapping_form():
    """docker-compose also supports `environment:` as a mapping (KEY: value) instead
    of a list of "KEY=value" strings -- both forms are legal and used in this repo."""
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
        f.write("services:\n  fake:\n    environment:\n      FOO: bar\n      BAZ: ${BAZ}\n")
        path = Path(f.name)
    try:
        keys, has_env_file = parity._read_compose_env_keys(path, "orion-fake")
        assert keys == {"FOO", "BAZ"}
        assert has_env_file is False
    finally:
        path.unlink()


def test_compose_env_keys_catches_differently_named_interpolation_in_environment():
    """2026-08-21 regression: a value in `environment:` can interpolate a
    .env_example key with a DIFFERENT name than the container-side key it's
    assigned to -- e.g. a (since retired) service's
    `CLAUDE_CONFIG_DIR=${SVC_CLAUDE_CONFIG_DIR:-/root/.claude}`.
    Before this fix, `_interpolated_keys` was called with
    `skip_key="environment"`, which skipped this case entirely (only the
    left-hand key name "CLAUDE_CONFIG_DIR" was ever counted), producing a
    false "missing key" for SVC_CLAUDE_CONFIG_DIR the
    moment that service's last non-environment interpolation of the same
    var was removed (the credentials.json bind mount, retired the same
    day). This test locks in the fixed behavior directly, independent of
    that service's own compose file changing further."""
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
        f.write(
            "services:\n"
            "  fake:\n"
            "    environment:\n"
            "      - CONTAINER_SIDE_NAME=${DIFFERENTLY_NAMED_EXAMPLE_KEY:-/root/.claude}\n"
        )
        path = Path(f.name)
    try:
        keys, has_env_file = parity._read_compose_env_keys(path, "orion-fake")
        assert keys == {"CONTAINER_SIDE_NAME", "DIFFERENTLY_NAMED_EXAMPLE_KEY"}
        assert has_env_file is False
    finally:
        path.unlink()


def test_compose_env_file_directive_detected_inline():
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
        f.write("services:\n  fake:\n    env_file: .env\n")
        path = Path(f.name)
    try:
        _, has_env_file = parity._read_compose_env_keys(path, "orion-fake")
        assert has_env_file is True
    finally:
        path.unlink()


def test_compose_env_file_directive_detected_list_form():
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
        f.write("services:\n  fake:\n    env_file:\n      - .env\n      - .env.local\n")
        path = Path(f.name)
    try:
        _, has_env_file = parity._read_compose_env_keys(path, "orion-fake")
        assert has_env_file is True
    finally:
        path.unlink()


def test_compose_env_file_directive_detected_extended_mapping_form():
    """Real syntax from services/orion-hub/docker-compose.yml -- the plain string-list
    regex this script used before couldn't recognize `- path: .env` entries, producing
    a false-negative has_env_file=False and a wall of bogus 'missing' keys."""
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False) as f:
        f.write(
            "services:\n  fake:\n    env_file:\n      - path: .env\n        required: false\n"
        )
        path = Path(f.name)
    try:
        _, has_env_file = parity._read_compose_env_keys(path, "orion-fake")
        assert has_env_file is True
    finally:
        path.unlink()


def test_multi_service_compose_scopes_to_matching_service(tmp_path):
    """A sidecar service's own environment: keys must never leak into the checked
    service's result -- e.g. a bundled monitoring container's env vars getting
    reported as if they were the app's own."""
    compose = tmp_path / "docker-compose.yml"
    compose.write_text(
        "services:\n"
        "  recall:\n"
        "    environment:\n"
        "      - FOO=${FOO}\n"
        "  sidecar-metrics:\n"
        "    environment:\n"
        "      - SIDECAR_ONLY_KEY=${SIDECAR_ONLY_KEY}\n",
        encoding="utf-8",
    )
    keys, has_env_file = parity._read_compose_env_keys(compose, "orion-recall")
    assert keys == {"FOO"}
    assert "SIDECAR_ONLY_KEY" not in keys


def test_multi_service_compose_raises_when_ambiguous(tmp_path):
    compose = tmp_path / "docker-compose.yml"
    compose.write_text(
        "services:\n"
        "  app-a:\n"
        "    environment:\n"
        "      - FOO=${FOO}\n"
        "  app-b:\n"
        "    environment:\n"
        "      - BAR=${BAR}\n",
        encoding="utf-8",
    )
    with pytest.raises(parity.ServiceSelectionError):
        parity._read_compose_env_keys(compose, "orion-unrelated")


def test_main_reports_missing_keys_and_fails(tmp_path, monkeypatch, capsys):
    services_dir = _make_service(
        tmp_path,
        env_example="FOO=bar\nBAZ=\nQUX=1\n",
        compose="services:\n  fake:\n    environment:\n      - FOO=${FOO}\n",
    )
    monkeypatch.setattr(parity, "_REPO_ROOT", tmp_path)
    exit_code = parity.main(["orion-fake"])
    assert exit_code == 1
    out = capsys.readouterr().out
    assert "BAZ" in out
    assert "QUX" in out
    # FOO is already covered by the compose file -- it must not appear in the
    # reported missing-keys list, only in the summary line.
    missing_section = out.split("environment: list:", 1)[1]
    assert "FOO" not in missing_section


def test_main_passes_when_all_keys_covered(tmp_path, monkeypatch):
    services_dir = _make_service(
        tmp_path,
        env_example="FOO=bar\nBAZ=\n",
        compose="services:\n  fake:\n    environment:\n      - FOO=${FOO}\n      - BAZ=${BAZ:-}\n",
    )
    monkeypatch.setattr(parity, "_REPO_ROOT", tmp_path)
    exit_code = parity.main(["orion-fake"])
    assert exit_code == 0


def test_main_passes_when_env_file_directive_present(tmp_path, monkeypatch):
    services_dir = _make_service(
        tmp_path,
        env_example="FOO=bar\nBAZ=\nQUX=1\n",
        compose="services:\n  fake:\n    env_file: .env\n",
    )
    monkeypatch.setattr(parity, "_REPO_ROOT", tmp_path)
    exit_code = parity.main(["orion-fake"])
    assert exit_code == 0


def test_main_report_only_never_fails(tmp_path, monkeypatch):
    services_dir = _make_service(
        tmp_path,
        env_example="FOO=bar\nBAZ=\n",
        compose="services:\n  fake:\n    environment:\n      - FOO=${FOO}\n",
    )
    monkeypatch.setattr(parity, "_REPO_ROOT", tmp_path)
    exit_code = parity.main(["orion-fake", "--report-only"])
    assert exit_code == 0


def test_main_missing_service_exits_two(tmp_path, monkeypatch):
    (tmp_path / "services").mkdir()
    monkeypatch.setattr(parity, "_REPO_ROOT", tmp_path)
    exit_code = parity.main(["does-not-exist"])
    assert exit_code == 2


def test_main_json_output_shape(tmp_path, monkeypatch, capsys):
    _make_service(
        tmp_path,
        env_example="FOO=bar\nBAZ=\n",
        compose="services:\n  fake:\n    environment:\n      - FOO=${FOO}\n",
    )
    monkeypatch.setattr(parity, "_REPO_ROOT", tmp_path)
    exit_code = parity.main(["orion-fake", "--json"])
    assert exit_code == 1
    import json

    payload = json.loads(capsys.readouterr().out)
    assert payload["service"] == "orion-fake"
    assert payload["missing_from_compose"] == ["BAZ"]
    assert payload["has_env_file_directive"] is False


def test_real_orion_recall_service_has_no_missing_keys():
    """Regression test: the actual orion-recall docker-compose.yml, checked against the
    actual .env_example. Fails if either file regresses to missing a key again -- this
    is the real gap this whole patch closed (30 keys, including RECALL_GRAPHITI_IN_CHAT
    /RECALL_GRAPHITI_ADAPTER_URL, were missing from environment: before this patch)."""
    exit_code = parity.main(["orion-recall", "--report-only"])
    assert exit_code == 0


def test_compose_merge_tags_are_read_not_a_crash(tmp_path):
    """Issue #4405: `ports: !override []` raised a YAML ConstructorError, so the service had no verdict."""
    path = tmp_path / "docker-compose.yml"
    path.write_text(
        "services:\n"
        "  fake:\n"
        "    ports: !override []\n"
        "    environment: !override\n"
        "      - FOO=${FOO}\n"
        "      - BAZ=${OTHER_NAME:-x}\n"
        "    env_file: !reset null\n"
        "    command: !override \"run: x: # ${IN_COMMAND}\"\n",
        encoding="utf-8",
    )
    keys, has_env_file = parity._read_compose_env_keys(path, "orion-fake")
    assert keys == {"FOO", "BAZ", "OTHER_NAME", "IN_COMMAND"}
    assert has_env_file is False   # reset: compose gives the container no env file


def test_every_real_compose_file_with_a_merge_tag_reaches_a_verdict(capsys):
    services = [p.parent.name for p in sorted((_REPO_ROOT / "services").glob("*/docker-compose.yml"))
                if "!override" in p.read_text(encoding="utf-8") or "!reset" in p.read_text(encoding="utf-8")]
    assert "orion-cortex-exec" in services
    for service in services:
        assert parity.main([service, "--json"]) in (0, 1), service
        assert f'"service": "{service}"' in capsys.readouterr().out
