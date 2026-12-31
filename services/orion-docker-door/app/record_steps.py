"""Subscribe to harness turn steps and append them beside the Docker record (A2).

Second process in the door container. Uses the same Record class (prefix=steps) and
append-only seal. Redis is required.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from app.door import Record, set_append_only

logger = logging.getLogger("orion.docker_door.steps")

DEFAULT_CHANNEL = "orion:harness:run:step"
# Bound the jsonb mirror: tool outputs can be huge (chats, memory reads).
_MAX_STRING = 4096
_MAX_LIST = 64
_MAX_DEPTH = 6


def _payload_of(raw: Any) -> dict[str, Any]:
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {}
    if not isinstance(raw, dict):
        return {}
    payload = raw.get("payload")
    return payload if isinstance(payload, dict) else raw


def _extract_tool_name(step: dict[str, Any]) -> str:
    raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
    if not isinstance(raw, dict):
        return ""
    message = raw.get("message") if isinstance(raw.get("message"), dict) else {}
    content = message.get("content")
    if not isinstance(content, list):
        return ""
    for block in content:
        if isinstance(block, dict) and block.get("name"):
            return str(block["name"])
    return ""


def _flatten_summary(step: dict[str, Any], *, index: Any) -> str:
    """Door-local summary: prefer governor-stamped summary, else tool name / type."""
    for key in ("summary", "text", "name"):
        val = step.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:500]
    tool = _extract_tool_name(step)
    raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
    rtype = ""
    if isinstance(raw, dict):
        rtype = str(raw.get("type") or "")
    kind = str(step.get("type") or step.get("kind") or rtype or "step")
    idx = index if index is not None else "?"
    if tool:
        return f"[{idx}] {kind}: {tool}"[:500]
    return f"[{idx}] {kind}"[:500]


def _bound(value: Any, *, depth: int = 0) -> Any:
    if depth >= _MAX_DEPTH:
        return "<max-depth>"
    if isinstance(value, str):
        if len(value) <= _MAX_STRING:
            return value
        return value[:_MAX_STRING] + f"…(+{len(value) - _MAX_STRING} chars)"
    if isinstance(value, list):
        head = [_bound(v, depth=depth + 1) for v in value[:_MAX_LIST]]
        if len(value) > _MAX_LIST:
            head.append(f"<+{len(value) - _MAX_LIST} items>")
        return head
    if isinstance(value, dict):
        return {str(k): _bound(v, depth=depth + 1) for k, v in list(value.items())[:128]}
    return value


def step_row(payload: dict[str, Any]) -> dict[str, Any]:
    """Flatten a HarnessRunStepV1-shaped payload (or envelope payload) for JSONL."""
    corr = str(payload.get("correlation_id") or "")
    step = payload.get("step") if isinstance(payload.get("step"), dict) else {}
    raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
    kind = (
        _extract_tool_name(step)
        or (str(raw.get("type")) if isinstance(raw, dict) and raw.get("type") else "")
        or step.get("type")
        or step.get("kind")
        or step.get("tool")
        or "step"
    )
    summary = _flatten_summary(step, index=payload.get("step_index"))
    return {
        "correlation_id": corr,
        "claimed_turn": corr,
        "step_index": payload.get("step_index"),
        "kind": str(kind),
        "summary": summary,
        "step": _bound(step),
        "schema_version": payload.get("schema_version") or "harness.run.step.v1",
    }


def handle_message(record: Record, raw: Any, *, stats: Optional[dict[str, int]] = None) -> bool:
    payload = _payload_of(raw)
    if not payload.get("correlation_id"):
        logger.warning("DOCKER_DOOR step_skip reason=no_correlation")
        if stats is not None:
            stats["dropped_payloads"] = int(stats.get("dropped_payloads") or 0) + 1
        return False
    try:
        idx = int(payload.get("step_index"))
    except (TypeError, ValueError):
        idx = 0
    # Cockpit markers use step_index=-1 (motor_boot / working_notes); not durable audit rows.
    if idx < 0:
        logger.info("DOCKER_DOOR step_skip reason=marker step_index=%s", idx)
        return False
    record.write(step_row(payload))
    if stats is not None:
        stats["written"] = int(stats.get("written") or 0) + 1
        stats["last_write_at"] = time.time()
    return True


def write_steps_status(folder: Path, stats: dict[str, Any]) -> None:
    path = folder / ".steps_status.json"
    payload = {
        "last_write_at": stats.get("last_write_at"),
        "written": int(stats.get("written") or 0),
        "reconnects": int(stats.get("reconnects") or 0),
        "dropped_payloads": int(stats.get("dropped_payloads") or 0),
        "write_errors": int(stats.get("write_errors") or 0),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    url = os.environ.get("ORION_BUS_URL", "").strip()
    if not url:
        raise SystemExit("ORION_BUS_URL is required for record_steps")
    channel = os.environ.get("DOCKER_DOOR_STEP_CHANNEL", DEFAULT_CHANNEL).strip() or DEFAULT_CHANNEL
    folder = Path(os.environ.get("DOCKER_DOOR_RECORD_DIR", "/record"))
    record = Record(folder, prefix="steps", seal=set_append_only)
    logger.info("DOCKER_DOOR steps_sealed_existing files=%d channel=%s", record.seal_existing(), channel)

    import redis  # type: ignore

    stop = {"flag": False}
    stats: dict[str, Any] = {
        "written": 0, "reconnects": 0, "dropped_payloads": 0, "write_errors": 0,
        "last_write_at": None,
    }

    def _stop(*_a: object) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    write_steps_status(folder, stats)

    while not stop["flag"]:
        try:
            client = redis.Redis.from_url(url, socket_connect_timeout=5, socket_timeout=5)
            pubsub = client.pubsub(ignore_subscribe_messages=True)
            pubsub.subscribe(channel)
            logger.info("DOCKER_DOOR steps_subscribed channel=%s", channel)
            while not stop["flag"]:
                msg = pubsub.get_message(timeout=1.0)
                if not msg:
                    continue
                if msg.get("type") != "message":
                    continue
                try:
                    handle_message(record, msg.get("data"), stats=stats)
                except Exception:  # noqa: BLE001
                    stats["write_errors"] = int(stats.get("write_errors") or 0) + 1
                    logger.exception("DOCKER_DOOR step_write_failed")
                write_steps_status(folder, stats)
        except Exception as exc:  # noqa: BLE001 -- reconnect
            stats["reconnects"] = int(stats.get("reconnects") or 0) + 1
            write_steps_status(folder, stats)
            logger.error("DOCKER_DOOR steps_bus_error error=%r; retry in 5s", exc)
            time.sleep(5)


if __name__ == "__main__":
    main()
