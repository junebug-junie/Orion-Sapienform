"""power-guard: an armed shutdown with no key file is loud at boot (safe-sandbox spec D4)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from app.main import shutdown_key_problem

CMD = "ssh -i /etc/powerguard/ssh_key root@host.docker.internal 'shutdown -h now'"


def test_missing_key_file_is_reported_when_armed(tmp_path: Path) -> None:
    missing = tmp_path / "ssh_key"
    missing.mkdir()  # what Docker leaves when the host file is missing
    settings = SimpleNamespace(POWER_GUARD_ENABLE_SHUTDOWN=True,
                               POWER_GUARD_SHUTDOWN_CMD=CMD.replace("/etc/powerguard/ssh_key", str(missing)))
    assert "not a file" in (shutdown_key_problem(settings, str(missing)) or "")
    key = tmp_path / "real_key"
    key.write_text("k")
    settings.POWER_GUARD_SHUTDOWN_CMD = CMD.replace("/etc/powerguard/ssh_key", str(key))
    assert shutdown_key_problem(settings, str(key)) is None


def test_a_rewritten_command_still_checks_the_key_file(tmp_path: Path) -> None:
    settings = SimpleNamespace(POWER_GUARD_ENABLE_SHUTDOWN=True, POWER_GUARD_SHUTDOWN_CMD="shutdown -h now")
    assert "not a file" in (shutdown_key_problem(settings, str(tmp_path / "missing")) or "")
    key = tmp_path / "real_key"
    key.write_text("k")
    assert shutdown_key_problem(settings, str(key)) is None


def test_not_armed_is_quiet(tmp_path: Path) -> None:
    settings = SimpleNamespace(POWER_GUARD_ENABLE_SHUTDOWN=False, POWER_GUARD_SHUTDOWN_CMD=CMD)
    assert shutdown_key_problem(settings, str(tmp_path / "none")) is None


def test_compose_mounts_the_key_outside_root_read_only() -> None:
    import yaml

    svc = yaml.safe_load((Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text())["services"]["power-guard"]
    keys = [v for v in svc["volumes"] if isinstance(v, dict) and v.get("target") == "/etc/powerguard/ssh_key"]
    assert len(keys) == 1, svc["volumes"]
    key = keys[0]
    assert "/root/" not in key["source"] and key["read_only"] is True
    assert key["bind"]["create_host_path"] is False  # a missing key fails up, not an empty directory
