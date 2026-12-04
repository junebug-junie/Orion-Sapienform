"""Subscribe to harness turn steps and append them beside the Docker record (A2).

Second process in the door container. Uses the same Record class (prefix=steps) and
append-only seal. Redis is required.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.door import Record, set_append_only

logger = logging.getLogger("orion.docker_door.steps")

DEFAULT_CHANNEL = "orion:harness:run:step"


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


def step_row(payload: dict[str, Any]) -> dict[str, Any]:
    """Flatten a HarnessRunStepV1-shaped payload (or envelope payload) for JSONL."""
    corr = str(payload.get("correlation_id") or "")
    step = payload.get("step") if isinstance(payload.get("step"), dict) else {}
    kind = step.get("type") or step.get("kind") or step.get("tool") or "step"
    summary = step.get("summary") or step.get("text") or step.get("name") or ""
    return {
        "correlation_id": corr,
        "claimed_turn": corr,
        "step_index": payload.get("step_index"),
        "kind": kind,
        "summary": str(summary)[:500],
        "step": step,
        "schema_version": payload.get("schema_version") or "harness.run.step.v1",
    }


def handle_message(record: Record, raw: Any) -> bool:
    payload = _payload_of(raw)
    if not payload.get("correlation_id"):
        logger.warning("DOCKER_DOOR step_skip reason=no_correlation")
        return False
    record.write(step_row(payload))
    return True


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

    def _stop(*_a: object) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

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
                    handle_message(record, msg.get("data"))
                except Exception:  # noqa: BLE001
                    logger.exception("DOCKER_DOOR step_write_failed")
        except Exception as exc:  # noqa: BLE001 -- reconnect
            logger.error("DOCKER_DOOR steps_bus_error error=%r; retry in 5s", exc)
            time.sleep(5)


if __name__ == "__main__":
    main()
