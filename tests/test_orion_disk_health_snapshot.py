"""scripts/ops/orion_disk_health_snapshot.py: the host half of the disk health skill (D4)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("orion_disk_health_snapshot",
                                              REPO / "scripts" / "ops" / "orion_disk_health_snapshot.py")
snap = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = snap
spec.loader.exec_module(snap)


def test_discovery_keeps_whole_disks_only(tmp_path: Path) -> None:
    sys_block, dev = tmp_path / "block", tmp_path / "dev"
    sys_block.mkdir()
    dev.mkdir()
    for name in ("sda", "sda1", "nvme0n1", "nvme0n1p1", "loop0", "dm-0", "vdb"):
        (sys_block / name).mkdir()
        (dev / name).touch()
    assert snap.discover_block_devices(sys_block, dev) == [str(dev / n) for n in ("nvme0n1", "sda", "vdb")]


def test_probe_records_a_missing_tool_instead_of_crashing() -> None:
    item = snap.probe("/dev/nvme0n1", "/nonexistent/smartctl", "/nonexistent/nvme")
    assert item["error"] == "smartctl_not_installed" and item["smartctl"] is None


def test_empty_output_is_an_error_not_a_null_payload(tmp_path: Path) -> None:
    tool = tmp_path / "smartctl"
    tool.write_text("#!/bin/sh\nexit 2\n")
    tool.chmod(0o755)
    code, data, error = snap._run_json([str(tool), "--json", "-a", "/dev/sda"])
    assert (code, data, error) == (2, None, "smartctl_no_output")


def test_main_writes_atomically_and_readable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(snap, "discover_block_devices", lambda: ["/dev/sda"])
    monkeypatch.setattr(snap, "probe", lambda d, s, n: {"device": d, "smartctl_exit": 0, "smartctl": {},
                                                        "error": None, "nvme_smart_log": None})
    assert snap.main(["--outdir", str(tmp_path), "--node", "athena"]) == 0
    out = tmp_path / "athena.json"
    data = json.loads(out.read_text())
    assert data["schema"] == "orion.disk_health_raw.v1" and data["devices"][0]["device"] == "/dev/sda"
    assert oct(out.stat().st_mode & 0o777) == "0o644"
    assert [p.name for p in tmp_path.iterdir()] == ["athena.json"]
