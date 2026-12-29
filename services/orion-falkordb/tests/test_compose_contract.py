import subprocess
from pathlib import Path

import yaml


SERVICE_ROOT = Path(__file__).resolve().parents[1]


def test_falkordb_data_bind_targets_live_redis_data_directory():
    compose = (SERVICE_ROOT / "docker-compose.yml").read_text()

    assert (
        "${FALKORDB_DATA_DIR:-/mnt/graphdb/falkordb}:/var/lib/falkordb/data"
        in compose
    )


def test_logins_are_read_from_a_file_on_the_data_disk_that_always_exists(tmp_path):
    """FalkorDB does not start when its login file is missing, and without one it forgets logins (issue #5267)."""
    service = yaml.safe_load((SERVICE_ROOT / "docker-compose.yml").read_text())["services"]["falkordb"]
    path = "/var/lib/falkordb/data/users.acl"
    assert service["environment"]["REDIS_ARGS"] == f"--aclfile {path}"
    assert path.endswith("/data/users.acl") and "/var/lib/falkordb/data && cat" in (SERVICE_ROOT / "scripts/pre_rebuild.sh").read_text()

    here = tmp_path / "users.acl"
    (tmp_path / "run.sh").write_text("#!/bin/sh\nexit 0\n")
    (tmp_path / "run.sh").chmod(0o755)
    shell, flag, line = service["entrypoint"]
    line = line.replace(path, str(here)).replace("/var/lib/falkordb/bin/run.sh", str(tmp_path / "run.sh"))
    subprocess.run([shell, flag, line], check=True)
    assert here.read_text() == "user default on nopass ~* &* +@all\n" and here.stat().st_mode & 0o077 == 0
    here.write_text("user default on nopass ~* &* +@all\nuser kept on #ab\n")
    subprocess.run([shell, flag, line], check=True)
    assert "kept" in here.read_text()
