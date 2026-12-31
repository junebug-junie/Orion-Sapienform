"""Hourly live host_reach census (safe-sandbox D3).

Third process in the door container. Reuses ``door.host_reach`` — does not fork the rule.
Writes ``census-YYYY-MM-DD.jsonl`` under the record folder and publishes
``orion:record:host_reach_census``. A daemon or inspect failure writes a ``census_failed``
row so Hub can go red/stale instead of calm.
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from app import bus_pub
from app.door import DEFAULT_DOCKER_ROOT, Record, docker_http_json, host_reach, set_append_only

logger = logging.getLogger("orion.docker_door.census")

DEFAULT_CHANNEL = "orion:record:host_reach_census"
DEFAULT_INTERVAL_SEC = 3600
DEFAULT_REGISTRY = "/app/config/host_reach.yaml"
KIND = "host.reach.census.v1"


def load_registry(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """services: key -> reason -> entry. Empty dict when missing/unreadable."""
    if not path.is_file():
        logger.warning("DOCKER_DOOR census_registry_missing path=%s", path)
        return {}
    try:
        import yaml  # type: ignore
    except ImportError:
        logger.error("DOCKER_DOOR census_registry_no_yaml path=%s", path)
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError) as exc:
        logger.error("DOCKER_DOOR census_registry_read_failed path=%s error=%r", path, exc)
        return {}
    services = data.get("services") if isinstance(data, Mapping) else None
    if not isinstance(services, Mapping):
        return {}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for key, reasons in services.items():
        if not isinstance(reasons, Mapping):
            continue
        cleaned: dict[str, dict[str, Any]] = {}
        for reason, entry in reasons.items():
            if isinstance(entry, Mapping):
                cleaned[str(reason)] = dict(entry)
        out[str(key)] = cleaned
    return out


def compose_key_from_labels(labels: Mapping[str, Any]) -> tuple[str, str]:
    """Return (compose_key, service) from Docker compose labels."""
    service = str(labels.get("com.docker.compose.service") or "").strip()
    config = str(labels.get("com.docker.compose.project.config_files") or "").strip()
    path = config.split(",")[-1].strip() if config else ""
    idx = path.find("services/")
    if idx >= 0 and service:
        return f"{path[idx:]}:{service}", service
    return "", service


def container_name(inspect: Mapping[str, Any]) -> str:
    name = str(inspect.get("Name") or "").lstrip("/")
    if name:
        return name
    for n in (inspect.get("Names") or []):
        text = str(n).lstrip("/")
        if text:
            return text
    return str(inspect.get("Id") or "")[:12]


def match_registry_entry(
    registry: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    compose_key: str,
    service: str,
    reason: str,
    container: str = "",
) -> tuple[str, str, str]:
    """Return (registry_status, matched_compose_key, matched_registry_reason).

    Live ``host_reach`` reasons can differ slightly from the CI registry (writable
    binds get a ``:rw`` suffix in the gate; ``devices`` may name paths). Match
    exact first, then registry specializations of the live reason — never a live
    path that is broader than what Juniper reviewed.

    Containers with no Orion-repo compose key (``compose_key`` empty — including
    external compose projects whose config path has no ``services/`` segment, e.g.
    zwave under ``/home/athena/zwave-js``) can be decided under
    ``hand_started:<container>`` (concrete name only; no wildcard).
    """
    candidates: list[str] = []
    if compose_key:
        candidates.append(compose_key)
    if service:
        for key in registry:
            if key.endswith(f":{service}") and key not in candidates:
                candidates.append(key)
    if not compose_key and container:
        hand = f"hand_started:{container}"
        if hand in registry:
            candidates.append(hand)

    for key in candidates:
        reasons = registry.get(key) or {}
        entry, matched_reason = _find_reason(reasons, reason)
        if entry is not None:
            status = str(entry.get("status") or "").strip() or "missing"
            return status, key, matched_reason
    return "missing", compose_key, ""


def _find_reason(
    reasons: Mapping[str, Mapping[str, Any]], reason: str
) -> tuple[Optional[Mapping[str, Any]], str]:
    """Match live reason to a registry key that is equal or more specific.

    A live path broader than the reviewed path must NOT count as decided
    (``bind:/mnt/storage-warm`` must not match ``bind:/mnt/storage-warm/orion-record:rw``).
    """
    if reason in reasons:
        return reasons[reason], reason
    if f"{reason}:rw" in reasons:
        return reasons[f"{reason}:rw"], f"{reason}:rw"
    if reason == "devices":
        for key, entry in reasons.items():
            if key == "devices" or key.startswith("devices:"):
                return entry, key
    # Registry may specialize the live reason (extra :suffix); live may not broaden.
    for key, entry in reasons.items():
        if key.startswith(reason + ":"):
            return entry, key
    return None, ""


def row_payload(
    *,
    run_id: str,
    run_at: datetime,
    status: str,
    error: str = "",
    container: str = "",
    service: str = "",
    compose_key: str = "",
    reason: str = "",
    registry_status: str = "",
    matched_registry_reason: str = "",
    drift: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": "host.reach.census.v1",
        "row_id": str(uuid.uuid4()),
        "run_id": run_id,
        "run_at": run_at.isoformat(),
        "status": status,
        "error": error,
        "container": container,
        "service": service,
        "compose_key": compose_key,
        "reason": reason,
        "registry_status": registry_status,
        "matched_registry_reason": matched_registry_reason,
        "drift": bool(drift),
    }


async def collect_rows(
    *,
    socket_path: str,
    registry: Mapping[str, Mapping[str, Mapping[str, Any]]],
    get_json: Callable[..., Any] = docker_http_json,
    reach: Callable[..., Optional[str]] = host_reach,
) -> list[dict[str, Any]]:
    """Inspect every running container; return census rows (marker or failure included)."""
    run_id = str(uuid.uuid4())
    run_at = datetime.now(timezone.utc)
    try:
        info = await get_json(socket_path, "/info")
        if not isinstance(info, dict):
            raise RuntimeError("docker_info_failed")
        docker_root = str(info.get("DockerRootDir") or DEFAULT_DOCKER_ROOT)
        listing = await get_json(socket_path, "/containers/json")
        if not isinstance(listing, list):
            raise RuntimeError("docker_containers_list_failed")
    except Exception as exc:  # noqa: BLE001 -- failure must be loud, not calm
        logger.error("DOCKER_DOOR census_failed error=%r", exc)
        return [row_payload(run_id=run_id, run_at=run_at, status="census_failed", error=repr(exc))]

    reaching: list[dict[str, Any]] = []
    inspect_ok = 0
    inspect_fail = 0
    for summary in listing:
        if not isinstance(summary, Mapping):
            continue
        cid = str(summary.get("Id") or "")
        if not cid:
            continue
        try:
            inspect = await get_json(socket_path, f"/containers/{cid}/json")
            if not isinstance(inspect, dict):
                raise RuntimeError(f"inspect_failed:{cid[:12]}")
        except Exception as exc:  # noqa: BLE001 -- one flap must not blank the whole run
            inspect_fail += 1
            short = cid[:12]
            logger.warning("DOCKER_DOOR census_inspect_skipped id=%s error=%r", short, exc)
            reaching.append(row_payload(
                run_id=run_id,
                run_at=run_at,
                status="inspect_failed",
                container=short,
                error=f"inspect_failed:{short}:{exc!r}",
            ))
            continue
        inspect_ok += 1
        reason = reach(inspect, docker_root=docker_root)
        if not reason:
            continue
        labels = (inspect.get("Config") or {}).get("Labels") or summary.get("Labels") or {}
        if not isinstance(labels, Mapping):
            labels = {}
        compose_key, service = compose_key_from_labels(labels)
        name = container_name(inspect)
        registry_status, matched_key, matched_reason = match_registry_entry(
            registry,
            compose_key=compose_key,
            service=service,
            reason=reason,
            container=name,
        )
        drift = registry_status != "decided"
        reaching.append(row_payload(
            run_id=run_id,
            run_at=run_at,
            status="ok",
            container=name,
            service=service,
            compose_key=matched_key or compose_key,
            reason=reason,
            registry_status=registry_status,
            matched_registry_reason=matched_reason,
            drift=drift,
        ))

    # Marker so an all-clear still stamps last good run_at for the Hub stale check.
    # census_failed is reserved for /info or list failure above — not one-container races.
    reaching.insert(0, row_payload(
        run_id=run_id,
        run_at=run_at,
        status="ok",
        error=f"inspect_ok={inspect_ok};inspect_fail={inspect_fail}" if inspect_fail else "",
    ))
    return reaching


def write_and_publish(
    rows: list[dict[str, Any]],
    *,
    record: Record,
    channel: str,
    publish: Callable[..., bool] = bus_pub.publish,
) -> int:
    """Append each row to the census JSONL and mirror to the bus. Returns publish ok count."""
    ok = 0
    for row in rows:
        record.write({k: v for k, v in row.items() if k != "ts"})
        payload = dict(row)
        if publish(channel, KIND, payload, correlation_id=str(row.get("run_id") or "")):
            ok += 1
    return ok


def write_census_socket_audit(
    *,
    folder: Path,
    run_id: str,
    inspect_ok: int,
    inspect_fail: int,
    reaching: int,
    publish: Callable[..., bool] = bus_pub.publish,
    call_channel: str = "orion:record:docker_call",
) -> None:
    """One visible docker-record row per census run (socket use is otherwise invisible).

    Per-container inspects stay in census-*.jsonl; this summary lands in docker-*.jsonl
    and mirrors to ``orion:record:docker_call`` so the audit lane sees the reader.
    """
    call_id = str(uuid.uuid4())
    ts = datetime.now(timezone.utc).isoformat()
    entry = {
        "call_id": call_id,
        "ts": ts,
        "method": "CENSUS",
        "path": "/containers/json+inspect",
        "container": "",
        "exec_cmd": None,
        "exec_user": "",
        "decision": "allow",
        "reason": f"census run_id={run_id} inspect_ok={inspect_ok} inspect_fail={inspect_fail} reaching={reaching}",
        "caller_ip": "census",
        "claimed_turn": "",
    }
    docker_record = Record(folder, prefix="docker", seal=set_append_only)
    docker_record.write(entry)
    publish(
        call_channel,
        "docker.door.call.v1",
        {
            "schema_version": "docker.door.call.v1",
            "call_id": call_id,
            "ts": ts,
            "method": "CENSUS",
            "path": "/containers/json+inspect",
            "target": "",
            "exec_cmd": None,
            "exec_user": "",
            "decision": "allow",
            "reason": entry["reason"],
            "caller": "census",
            "claimed_turn": "",
        },
        None,
    )


def write_census_status(folder: Path, stats: Mapping[str, Any]) -> None:
    path = folder / ".census_status.json"
    payload = {
        "last_run_at": stats.get("last_run_at"),
        "last_status": stats.get("last_status"),
        "last_error": stats.get("last_error") or "",
        "reaching": int(stats.get("reaching") or 0),
        "drift": int(stats.get("drift") or 0),
        "missing": int(stats.get("missing") or 0),
        "runs": int(stats.get("runs") or 0),
        "publish_ok": int(stats.get("publish_ok") or 0),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(__import__("json").dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


async def run_once(
    *,
    socket_path: str,
    record: Record,
    registry: Mapping[str, Mapping[str, Mapping[str, Any]]],
    channel: str,
    stats: dict[str, Any],
    get_json: Callable[..., Any] = docker_http_json,
    call_channel: str = "",
) -> None:
    rows = await collect_rows(socket_path=socket_path, registry=registry, get_json=get_json)
    published = write_and_publish(rows, record=record, channel=channel)
    status = str(rows[0].get("status") if rows else "census_failed")
    reaching = sum(1 for r in rows if r.get("container") and r.get("status") == "ok")
    drift = sum(1 for r in rows if r.get("drift"))
    missing = sum(1 for r in rows if r.get("registry_status") == "missing")
    inspect_fail = sum(1 for r in rows if r.get("status") == "inspect_failed")
    inspect_ok = max(0, len([r for r in rows if r.get("status") != "census_failed"]) - 1 - inspect_fail)
    # Marker error may carry inspect_ok/fail; prefer counting rows when present.
    marker_err = str(rows[0].get("error") or "") if rows else ""
    if "inspect_ok=" in marker_err:
        try:
            parts = dict(p.split("=", 1) for p in marker_err.split(";") if "=" in p)
            inspect_ok = int(parts.get("inspect_ok") or inspect_ok)
            inspect_fail = int(parts.get("inspect_fail") or inspect_fail)
        except ValueError:
            pass
    stats["runs"] = int(stats.get("runs") or 0) + 1
    stats["last_run_at"] = rows[0].get("run_at") if rows else datetime.now(timezone.utc).isoformat()
    stats["last_status"] = status
    stats["last_error"] = rows[0].get("error") if rows and status == "census_failed" else ""
    stats["reaching"] = reaching
    stats["drift"] = drift
    stats["missing"] = missing
    stats["publish_ok"] = int(stats.get("publish_ok") or 0) + published
    write_census_status(record.folder, stats)
    if status != "census_failed" and rows:
        try:
            write_census_socket_audit(
                folder=record.folder,
                run_id=str(rows[0].get("run_id") or ""),
                inspect_ok=inspect_ok,
                inspect_fail=inspect_fail,
                reaching=reaching,
                call_channel=call_channel or os.environ.get(
                    "DOCKER_DOOR_CALL_CHANNEL", "orion:record:docker_call"
                ),
            )
        except Exception:  # noqa: BLE001 -- census must not die on audit write
            logger.exception("DOCKER_DOOR census_socket_audit_failed")
    logger.info(
        "DOCKER_DOOR census_run status=%s reaching=%s drift=%s missing=%s published=%s/%s",
        status, reaching, drift, missing, published, len(rows),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    url = os.environ.get("ORION_BUS_URL", "").strip()
    if not url:
        raise SystemExit("ORION_BUS_URL is required for census")
    bus_pub.configure(url)
    socket_path = os.environ.get("DOCKER_DOOR_SOCKET", "/var/run/docker.sock")
    folder = Path(os.environ.get("DOCKER_DOOR_RECORD_DIR", "/record"))
    channel = os.environ.get("DOCKER_DOOR_CENSUS_CHANNEL", DEFAULT_CHANNEL).strip() or DEFAULT_CHANNEL
    registry_path = Path(
        os.environ.get("DOCKER_DOOR_HOST_REACH_REGISTRY", DEFAULT_REGISTRY).strip() or DEFAULT_REGISTRY
    )
    try:
        interval = max(60, int(os.environ.get("DOCKER_DOOR_CENSUS_INTERVAL_SEC", DEFAULT_INTERVAL_SEC)))
    except ValueError:
        interval = DEFAULT_INTERVAL_SEC

    record = Record(folder, prefix="census", seal=set_append_only)
    logger.info(
        "DOCKER_DOOR census_sealed_existing files=%d interval_sec=%s registry=%s",
        record.seal_existing(), interval, registry_path,
    )
    registry = load_registry(registry_path)
    stop = {"flag": False}
    stats: dict[str, Any] = {"runs": 0, "publish_ok": 0}

    def _stop(*_a: object) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    while not stop["flag"]:
        started = time.monotonic()
        try:
            asyncio.run(run_once(
                socket_path=socket_path,
                record=record,
                registry=registry,
                channel=channel,
                stats=stats,
            ))
        except Exception:  # noqa: BLE001 -- never silent; next hour retries
            logger.exception("DOCKER_DOOR census_run_crashed")
            fail_at = datetime.now(timezone.utc)
            fail_rows = [row_payload(
                run_id=str(uuid.uuid4()), run_at=fail_at, status="census_failed",
                error="census_run_crashed",
            )]
            try:
                write_and_publish(fail_rows, record=record, channel=channel)
            except Exception:  # noqa: BLE001
                logger.exception("DOCKER_DOOR census_failed_row_unwritable")
            stats["last_run_at"] = fail_at.isoformat()
            stats["last_status"] = "census_failed"
            stats["last_error"] = "census_run_crashed"
            write_census_status(folder, stats)
        # Reload each cycle. Compose mounts host_reach.yaml :ro so a Juniper edit
        # lands without image rebuild; the baked COPY is only the no-mount fallback.
        registry = load_registry(registry_path)
        elapsed = time.monotonic() - started
        remaining = max(1.0, interval - elapsed)
        end = time.monotonic() + remaining
        while not stop["flag"] and time.monotonic() < end:
            time.sleep(min(1.0, end - time.monotonic()))


if __name__ == "__main__":
    main()
