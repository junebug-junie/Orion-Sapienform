"""Thin Redis pub for the door (safe-sandbox A2). Stdlib-shaped: redis is the only dep.

Builds a minimal orion.envelope JSON so sql-writer can ingest without the door importing
orion.core.bus. Publish failures never raise into the Docker path; callers check bus_ok().
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger("orion.docker_door.bus")

_lock = threading.Lock()
_client: Any = None
_url: str = ""
_last_ok: float = 0.0
_last_err: Optional[str] = None
SOURCE = {"name": "orion-docker-door", "node": "athena"}


def configure(url: str) -> None:
    global _url, _client, _last_ok, _last_err
    with _lock:
        _url = (url or "").strip()
        _client = None
        _last_ok = 0.0
        _last_err = None if _url else "ORION_BUS_URL empty"


def bus_status() -> str:
    """ok | down | unknown — for /_door/health.

    A failed ping/publish sets ``_last_err`` and clears the last-success stamp, so a
    mid-flight outage reports ``down`` (not ``ok``/``unknown`` until the next success).
    """
    if not _url:
        return "down"
    with _lock:
        if _last_err:
            return "down"
        if _last_ok and (time.monotonic() - _last_ok) < 300:
            return "ok"
        return "unknown"


def _get_client() -> Any:
    global _client
    if not _url:
        return None
    if _client is not None:
        return _client
    try:
        import redis  # type: ignore
    except ImportError as exc:
        raise RuntimeError("redis package missing in door image") from exc
    _client = redis.Redis.from_url(_url, socket_connect_timeout=2, socket_timeout=2)
    return _client


def publish(channel: str, kind: str, payload: dict[str, Any],
            correlation_id: Optional[str] = None) -> bool:
    """PUBLISH one envelope. True on success. Never raises."""
    global _last_ok, _last_err, _client
    if not _url:
        return False
    corr = correlation_id or str(uuid.uuid4())
    envelope = {
        "schema": "orion.envelope",
        "schema_version": "2.0.0",
        "id": str(uuid.uuid4()),
        "correlation_id": corr,
        "kind": kind,
        "source": SOURCE,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "payload": payload,
        "trace": {},
        "causality_chain": [],
    }
    try:
        with _lock:
            client = _get_client()
            if client is None:
                _last_err = "no client"
                return False
            client.publish(channel, json.dumps(envelope, default=str))
            _last_ok = time.monotonic()
            _last_err = None
        return True
    except Exception as exc:  # noqa: BLE001 -- bus must never stop the door
        with _lock:
            _last_err = repr(exc)
            _last_ok = 0.0
            _client = None
        logger.warning("DOCKER_DOOR bus_publish_failed channel=%s error=%r", channel, exc)
        return False


def ping() -> bool:
    """Refresh bus_status. True when PING works."""
    global _last_ok, _last_err, _client
    if not _url:
        return False
    try:
        with _lock:
            client = _get_client()
            if client is None:
                return False
            client.ping()
            _last_ok = time.monotonic()
            _last_err = None
        return True
    except Exception as exc:  # noqa: BLE001
        with _lock:
            _last_err = repr(exc)
            _last_ok = 0.0
            _client = None
        return False
