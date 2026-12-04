"""skills.storage.disk_health_snapshot.v1 reads the host's snapshot file (safe-sandbox spec D4).

cortex-exec no longer runs smartctl/nvme (that needed privileged: true). The host writes
<dir>/<node>.json on a timer (scripts/ops/orion_disk_health_snapshot.py); the skill normalizes it.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from app import disk_health  # imports without registering verbs

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)


def _write(folder: Path, node: str, observed: datetime, devices: list) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{node}.json").write_text(json.dumps({
        "schema": "orion.disk_health_raw.v1", "node_name": node,
        "observed_at_utc": observed.strftime("%Y-%m-%dT%H:%M:%SZ"), "devices": devices}))


ATA = {"device": "/dev/sda", "smartctl_exit": 0, "error": None, "nvme_smart_log": None,
       "smartctl": {"device": {"protocol": "ATA"}, "model_name": "Samsung", "smart_status": {"passed": True},
                    "temperature": {"current": 31}}}
NVME = {"device": "/dev/nvme0n1", "smartctl_exit": 0, "error": None,
        "smartctl": {"device": {"protocol": "NVMe"}, "smart_status": {"passed": True}},
        "nvme_smart_log": {"temperature": 36, "percentage_used": 12, "media_errors": 0}}


def test_fresh_snapshot_is_normalized(tmp_path: Path) -> None:
    _write(tmp_path, "athena", NOW - timedelta(minutes=10), [ATA, NVME])
    out = disk_health.read_disk_health_snapshot(tmp_path, node_name="athena", max_age_sec=7200, now=NOW)
    assert out["stale"] is False and out["source"] == "host_snapshot"
    assert out["summary"]["healthy"] == 2
    by_dev = {d["device"]: d for d in out["devices"]}
    assert by_dev["/dev/sda"]["temperature_c"] == 31.0
    assert by_dev["/dev/nvme0n1"]["percentage_used"] == 12
    assert all("snapshot_stale" not in (d.get("parse_warnings") or []) for d in out["devices"])


def test_missing_snapshot_is_unavailable_not_empty_success(tmp_path: Path) -> None:
    _write(tmp_path, "athena", NOW, [ATA])
    out = disk_health.read_disk_health_snapshot(tmp_path, node_name="circe", max_age_sec=7200, now=NOW)
    assert out["available"] is False and out["reason"] == "disk_health_snapshot_missing"
    assert out["other_snapshots"] == ["athena"]


def test_wrong_schema_is_refused(tmp_path: Path) -> None:
    (tmp_path).mkdir(parents=True, exist_ok=True)
    (tmp_path / "athena.json").write_text(json.dumps({
        "schema": "orion.disk_health_raw.v0", "devices": [ATA]}))
    out = disk_health.read_disk_health_snapshot(tmp_path, node_name="athena", max_age_sec=7200, now=NOW)
    assert out["available"] is False and out["reason"] == "disk_health_snapshot_bad_schema"


def test_old_snapshot_marks_every_device_stale(tmp_path: Path) -> None:
    _write(tmp_path, "athena", NOW - timedelta(hours=5), [ATA])
    out = disk_health.read_disk_health_snapshot(tmp_path, node_name="athena", max_age_sec=7200, now=NOW)
    assert out["stale"] is True
    assert "snapshot_stale" in out["devices"][0]["parse_warnings"]


def test_probe_error_and_device_filter(tmp_path: Path) -> None:
    broken = {"device": "/dev/sdb", "smartctl_exit": None, "smartctl": None, "error": "smartctl_not_installed",
              "nvme_smart_log": None}
    _write(tmp_path, "athena", NOW, [ATA, broken])
    out = disk_health.read_disk_health_snapshot(tmp_path, node_name="athena", max_age_sec=7200, now=NOW,
                                                  wanted={"/dev/sdb"})
    assert [d["device"] for d in out["devices"]] == ["/dev/sdb"]
    assert out["devices"][0]["overall_health"] == "unsupported"


def test_wanted_device_missing_from_snapshot_is_reported(tmp_path: Path) -> None:
    _write(tmp_path, "athena", NOW, [ATA])
    out = disk_health.read_disk_health_snapshot(tmp_path, node_name="athena", max_age_sec=7200, now=NOW,
                                                wanted={"/dev/sdz"})
    assert out["devices"][0]["parse_warnings"] == ["device_not_in_snapshot"]
    assert out["summary"]["warning"] == 1


def test_snapshot_with_no_devices_is_unavailable(tmp_path: Path) -> None:
    _write(tmp_path, "athena", NOW, [])
    out = disk_health.read_disk_health_snapshot(tmp_path, node_name="athena", max_age_sec=7200, now=NOW)
    assert out["available"] is False and out["reason"] == "disk_health_snapshot_empty"


def test_compose_has_no_privileged_and_mounts_the_snapshot_read_only() -> None:
    compose = Path(__file__).resolve().parents[1] / "docker-compose.yml"
    data = yaml.load(compose.read_text(), Loader=_Loader)
    base = data["services"]["cortex-exec"]
    assert "privileged" not in base
    assert any(str(v).endswith(":/hostfs/disk_health:ro") for v in base["volumes"])


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor("!override", lambda loader, node: None)
