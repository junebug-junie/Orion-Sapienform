"""Disk health: normalize the host's smartctl/nvme snapshot (skills.storage.disk_health_snapshot.v1).

The host runs smartctl/nvme on a timer (scripts/ops/orion_disk_health_snapshot.py) and writes
<dir>/<node>.json; cortex-exec reads it through a read-only bind, so it needs no privileged mode
(safe-sandbox spec D4, 2026-12-03). Kept out of verb_adapters so it imports without registering verbs.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except Exception:
        return None


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except Exception:
        return None


def _normalize_smartctl_device(*, node_name: str, device: str, payload: Dict[str, Any], exit_status: int) -> Dict[str, Any]:
    smart_status = payload.get("smart_status") if isinstance(payload.get("smart_status"), dict) else {}
    model_name = payload.get("model_name") or payload.get("model_family") or payload.get("product")
    serial_number = payload.get("serial_number")
    temp = payload.get("temperature") if isinstance(payload.get("temperature"), dict) else {}
    ata = payload.get("ata_smart_attributes") if isinstance(payload.get("ata_smart_attributes"), dict) else {}
    table = ata.get("table") if isinstance(ata.get("table"), list) else []
    attrs = {str(item.get("name") or "").lower(): item for item in table if isinstance(item, dict)}
    protocol = str(payload.get("device", {}).get("protocol") or payload.get("device", {}).get("type") or "unknown").lower()
    nvme = payload.get("nvme_smart_health_information_log") if isinstance(payload.get("nvme_smart_health_information_log"), dict) else {}
    return {
        "node_name": node_name,
        "device": device,
        "protocol": protocol,
        "model": model_name,
        "serial": serial_number,
        "health_passed": smart_status.get("passed"),
        "overall_health": "passed" if smart_status.get("passed") else ("failed" if smart_status else "unknown"),
        "temperature_c": _safe_float(temp.get("current") or nvme.get("temperature")),
        "power_on_hours": _safe_int((payload.get("power_on_time") or {}).get("hours")),
        "critical_warning": nvme.get("critical_warning"),
        "percentage_used": _safe_int(nvme.get("percentage_used")),
        "media_errors": _safe_int(nvme.get("media_errors")),
        "available_spare": _safe_int(nvme.get("available_spare")),
        "reallocated_sectors": _safe_int((attrs.get("reallocated_sector_ct") or {}).get("raw", {}).get("value")),
        "pending_sectors": _safe_int((attrs.get("current_pending_sector") or {}).get("raw", {}).get("value")),
        "raw_exit_status": exit_status,
        "parse_warnings": [],
        "observed_at_utc": _utc_now_iso(),
    }


def _normalize_nvme_smart_log(*, node_name: str, device: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "node_name": node_name,
        "device": device,
        "protocol": "nvme",
        "model": payload.get("model_number"),
        "serial": payload.get("serial_number"),
        "health_passed": None,
        "overall_health": "unknown",
        "temperature_c": _safe_float(payload.get("temperature")),
        "power_on_hours": _safe_int(payload.get("power_on_hours")),
        "critical_warning": payload.get("critical_warning"),
        "percentage_used": _safe_int(payload.get("percentage_used")),
        "media_errors": _safe_int(payload.get("media_errors")),
        "available_spare": _safe_int(payload.get("available_spare")),
        "reallocated_sectors": None,
        "pending_sectors": None,
        "raw_exit_status": 0,
        "parse_warnings": [],
        "observed_at_utc": _utc_now_iso(),
    }


_NVME_METRIC_KEYS = ("temperature_c", "power_on_hours", "critical_warning", "percentage_used", "media_errors",
                     "available_spare")
SCHEMA = "orion.disk_health_raw.v1"


def other_snapshot_names(folder: Path, node_name: str) -> List[str]:
    """Other *.json stems in the folder. A name here with a missing file is a naming bug, not a dead timer."""
    if not folder.is_dir():
        return []
    return sorted(p.stem for p in folder.glob("*.json") if p.stem != node_name)


def read_disk_health_snapshot(
    folder: Path,
    *,
    node_name: str,
    max_age_sec: float,
    wanted: Optional[set] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """The skill's result from <folder>/<node_name>.json (schema orion.disk_health_raw.v1)."""
    path = folder / f"{node_name}.json"
    empty_summary = {"healthy": 0, "warning": 0, "failed": 0, "unsupported": 0}
    others = other_snapshot_names(folder, node_name)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"node_name": node_name, "available": False, "reason": "disk_health_snapshot_missing",
                "snapshot_path": str(path), "other_snapshots": others, "devices": [], "summary": empty_summary,
                "observed_at_utc": _utc_now_iso()}
    except (OSError, ValueError) as exc:
        return {"node_name": node_name, "available": False, "reason": "disk_health_snapshot_unreadable",
                "detail": str(exc)[:200], "snapshot_path": str(path), "devices": [], "summary": empty_summary,
                "observed_at_utc": _utc_now_iso()}
    if not isinstance(raw, dict) or not isinstance(raw.get("devices"), list):
        return {"node_name": node_name, "available": False, "reason": "disk_health_snapshot_unreadable",
                "snapshot_path": str(path), "devices": [], "summary": empty_summary, "observed_at_utc": _utc_now_iso()}
    if raw.get("schema") != SCHEMA:
        return {"node_name": node_name, "available": False, "reason": "disk_health_snapshot_bad_schema",
                "schema": raw.get("schema"), "snapshot_path": str(path), "devices": [], "summary": empty_summary,
                "observed_at_utc": _utc_now_iso()}
    observed = str(raw.get("observed_at_utc") or "")
    age_sec: Optional[float] = None
    try:
        when = datetime.fromisoformat(observed.replace("Z", "+00:00"))
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        age_sec = max(0.0, ((now or datetime.now(timezone.utc)) - when).total_seconds())
    except ValueError:
        age_sec = None
    stale = age_sec is None or age_sec > max_age_sec
    items: List[Dict[str, Any]] = []
    for entry in raw["devices"]:
        if not isinstance(entry, dict):
            continue
        dev = str(entry.get("device") or "").strip()
        if not dev or (wanted is not None and dev not in wanted):
            continue
        smart = entry.get("smartctl")
        if entry.get("error") or not isinstance(smart, dict):
            error = str(entry.get("error") or "smartctl_json_parse_failed")
            health = "unsupported" if error.endswith("_not_installed") else "failed"
            item = {"node_name": node_name, "device": dev, "overall_health": health,
                    "raw_exit_status": entry.get("smartctl_exit"), "parse_warnings": [error],
                    "observed_at_utc": observed}
        else:
            item = _normalize_smartctl_device(node_name=node_name, device=dev, payload=smart,
                                              exit_status=entry.get("smartctl_exit"))
            item["observed_at_utc"] = observed
            nvme_log = entry.get("nvme_smart_log")
            if "nvme" in str(item.get("protocol") or "").lower():
                if isinstance(nvme_log, dict):
                    # Only the nvme metrics. The old code used item.update(), which overwrote smartctl's
                    # verdict with "unknown", so an NVMe disk could never read healthy.
                    nv = _normalize_nvme_smart_log(node_name=node_name, device=dev, payload=nvme_log)
                    for key in _NVME_METRIC_KEYS:
                        if nv.get(key) is not None:
                            item[key] = nv[key]
                else:
                    item["parse_warnings"] = list(item.get("parse_warnings") or []) + ["nvme_smart_log_unavailable"]
        if stale:
            item["parse_warnings"] = list(item.get("parse_warnings") or []) + ["snapshot_stale"]
        items.append(item)
    if wanted is not None:
        # A device the caller asked for that the host did not probe is an answer too, not silence.
        seen = {item["device"] for item in items}
        for dev in sorted(wanted - seen):
            items.append({"node_name": node_name, "device": dev, "overall_health": "unknown",
                          "raw_exit_status": None, "parse_warnings": ["device_not_in_snapshot"],
                          "observed_at_utc": observed})
    if not items:
        return {"node_name": node_name, "available": False, "reason": "disk_health_snapshot_empty",
                "snapshot_path": str(path), "devices": [], "summary": empty_summary, "observed_at_utc": observed}
    summary = {
        "healthy": sum(1 for item in items if item.get("overall_health") in {"passed", "healthy"}),
        "warning": sum(1 for item in items if item.get("overall_health") in {"warning", "unknown"}),
        "failed": sum(1 for item in items if item.get("overall_health") in {"failed"}),
        "unsupported": sum(1 for item in items if item.get("overall_health") in {"unsupported"}),
    }
    return {"node_name": node_name, "observed_at_utc": observed, "snapshot_age_sec": age_sec, "stale": stale,
            "source": "host_snapshot", "devices": items, "summary": summary}
