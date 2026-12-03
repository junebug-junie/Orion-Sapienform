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


def test_not_armed_is_quiet(tmp_path: Path) -> None:
    settings = SimpleNamespace(POWER_GUARD_ENABLE_SHUTDOWN=False, POWER_GUARD_SHUTDOWN_CMD=CMD)
    assert shutdown_key_problem(settings, str(tmp_path / "none")) is None


def test_compose_mounts_the_key_outside_root_read_only() -> None:
    lines = (Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text().splitlines()
    mounts = [ln.strip() for ln in lines if ln.strip().startswith("- ") and "ssh_key" in ln]
    assert mounts and all("/root/" not in m and m.endswith(":/etc/powerguard/ssh_key:ro") for m in mounts), mounts
