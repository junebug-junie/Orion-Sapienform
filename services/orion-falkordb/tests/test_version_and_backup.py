"""FalkorDB's version is pinned, and no upgrade starts without a copy of the graph data."""
import os
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "pre_rebuild.sh"

FAKE_DOCKER = """#!/usr/bin/env bash
case "$*" in
  inspect*) [ "$FAKE_RUNNING" = 1 ] && echo true || exit 1 ;;
  *"MODULE LIST") printf 'name\\nvectorset\\nver\\n1\\nname\\ngraph\\nver\\n41811\\npath\\n' ;;
  *" TIME") printf '100\\n5\\n' ;;
  *"INFO persistence") printf 'rdb_last_save_time:%s\\r\\nrdb_last_bgsave_status:%s\\r\\n' "$FAKE_SAVED" "$FAKE_STATUS" ;;
esac
"""


def _run(tmp_path: Path, *, running=True, saved=100, status="ok", data=b"graphs"):
    (tmp_path / "bin").mkdir(exist_ok=True)
    fake = tmp_path / "bin" / "docker"
    fake.write_text(FAKE_DOCKER)
    fake.chmod(0o755)
    (tmp_path / "data").mkdir(exist_ok=True)
    if data is not None:
        (tmp_path / "data" / "dump.rdb").write_bytes(data)
    proc = subprocess.run(
        ["bash", str(SCRIPT)], capture_output=True, text=True, timeout=30,
        env={
            **os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            "FALKORDB_CONTAINER": "fake", "FALKORDB_DATA_DIR": str(tmp_path / "data"),
            "FALKORDB_BACKUP_DIR": str(tmp_path / "backups"), "FALKORDB_SAVE_WAIT_SEC": "1",
            "FAKE_RUNNING": "1" if running else "0", "FAKE_SAVED": str(saved), "FAKE_STATUS": status,
        },
    )
    return proc, sorted((tmp_path / "backups").glob("*"))


def test_the_image_is_an_exact_version_and_env_cannot_change_it():
    image = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["falkordb"]["image"]
    assert re.fullmatch(r"falkordb/falkordb:v\d+\.\d+\.\d+", image), image
    assert "FALKORDB_IMAGE" not in (ROOT / ".env_example").read_text()


def test_the_pull_can_run_the_backup():
    assert os.access(SCRIPT, os.X_OK), "the rebuild script skips a pre_rebuild.sh that is not executable"


def test_a_fresh_save_is_copied_under_the_running_version(tmp_path):
    proc, copies = _run(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert [c.name.split("-")[1] for c in copies] == ["41811"]
    assert copies[0].read_bytes() == b"graphs"
    assert copies[0].stat().st_mode & 0o077 == 0


def test_no_finished_save_stops_the_rebuild(tmp_path):
    proc, copies = _run(tmp_path, saved=99)
    assert proc.returncode != 0 and copies == []


def test_a_failed_save_stops_the_rebuild(tmp_path):
    proc, copies = _run(tmp_path, status="err")
    assert proc.returncode != 0 and copies == []


def test_a_missing_data_file_stops_the_rebuild(tmp_path):
    proc, copies = _run(tmp_path, data=None)
    assert proc.returncode != 0 and copies == []


def test_a_first_install_has_nothing_to_copy(tmp_path):
    proc, copies = _run(tmp_path, running=False, data=None)
    assert proc.returncode == 0 and copies == []


def test_a_stopped_database_is_still_copied(tmp_path):
    proc, copies = _run(tmp_path, running=False)
    assert proc.returncode == 0 and len(copies) == 1


def test_old_copies_of_another_version_are_kept(tmp_path):
    (tmp_path / "backups").mkdir()
    for name in ["dump-41000-20260101T000000Z.rdb", *(f"dump-41811-2026010{i}T000000Z.rdb" for i in range(1, 5))]:
        (tmp_path / "backups" / name).write_bytes(b"old")
    proc, copies = _run(tmp_path)
    names = [c.name for c in copies]
    assert proc.returncode == 0, proc.stderr
    assert "dump-41000-20260101T000000Z.rdb" in names
    assert len([n for n in names if n.startswith("dump-41811-")]) == 3
