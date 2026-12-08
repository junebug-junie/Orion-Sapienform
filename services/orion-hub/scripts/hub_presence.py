"""Hub presence — Orion's chat liveness as a self-state observable.

Records chat-turn timestamps in-process and mirrors a small snapshot to the
``substrate_hub_presence`` Postgres row (single-row upsert, presence_id='hub')
read back by the Hub's own substrate observability route
(``substrate_observability_routes._hub_presence_section``). Originally written
for the self-state runtime's ``SelfStateV1.hub_presence``; that consumer and
schema are retired (2026-07-22 / 2026-10-07), the observability read is the
live one.

Every path here is best-effort: a presence write must NEVER break a chat turn.
Apply ``services/orion-sql-db/manual_migration_hub_presence_v1.sql`` before
expecting rows; without it (or without POSTGRES_URI) only the in-process
snapshot is available.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger("orion-hub.hub_presence")

_TURNS_WINDOW_SEC = 300.0
_ACTIVE_MAX_AGE_SEC = 120.0
_IDLE_MAX_AGE_SEC = 900.0
# At most one Postgres upsert per this interval; turns between writes still
# land in the in-process deque and are reflected in the next snapshot.
_WRITE_MIN_INTERVAL_SEC = 5.0

_turn_timestamps: deque[float] = deque(maxlen=200)
_last_browse_at: float | None = None
_last_browse_path: str | None = None
_last_write_at: float = 0.0
_last_browse_event_at: float = 0.0
_BROWSE_EVENT_MIN_INTERVAL_SEC = 60.0
_lock = threading.Lock()


def reset() -> None:
    """Test helper: clear in-process presence state."""
    global _last_write_at
    with _lock:
        _turn_timestamps.clear()
        _last_browse_at = None
        _last_browse_path = None
        _last_write_at = 0.0


def presence_snapshot(now: float | None = None) -> dict[str, Any] | None:
    """Presence from in-process turn/browse history.

    Returns None only when there is neither a chat turn nor a browse ping yet
    (Orion PR #4627 r2 q6: browse alone must still write a presence row).
    """
    ts = float(now if now is not None else time.time())
    with _lock:
        turns = list(_turn_timestamps)
        browse_at = _last_browse_at
        browse_path = _last_browse_path
    if not turns and browse_at is None:
        return None
    if turns:
        last_turn_age_sec = max(0.0, ts - turns[-1])
        recent = sum(1 for t in turns if ts - t <= _TURNS_WINDOW_SEC)
        if last_turn_age_sec < _ACTIVE_MAX_AGE_SEC:
            health = "active"
        elif last_turn_age_sec < _IDLE_MAX_AGE_SEC:
            health = "idle"
        else:
            health = "dormant"
        out: dict[str, Any] = {
            "last_turn_age_sec": round(last_turn_age_sec, 3),
            "turns_per_minute": round(recent / (_TURNS_WINDOW_SEC / 60.0), 3),
            "connection_health": health,
        }
    else:
        # Browse-only: no chat yet after restart. Do not invent turn ages.
        out = {
            "last_turn_age_sec": None,
            "turns_per_minute": 0.0,
            "connection_health": "browse_only",
        }
    if browse_at is not None:
        out["last_browse_age_sec"] = round(max(0.0, ts - browse_at), 3)
        if browse_path:
            out["browse_path"] = browse_path
    return out


def _write_snapshot_to_postgres(snapshot: dict[str, Any]) -> None:
    uri = os.getenv("POSTGRES_URI", "").strip()
    if not uri:
        return
    try:
        import json

        from sqlalchemy import create_engine, text

        engine = create_engine(uri, pool_pre_ping=True)
        try:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO substrate_hub_presence (presence_id, generated_at, presence_json, updated_at)
                        VALUES ('hub', now(), CAST(:presence_json AS jsonb), now())
                        ON CONFLICT (presence_id) DO UPDATE SET
                            generated_at = EXCLUDED.generated_at,
                            presence_json = EXCLUDED.presence_json,
                            updated_at = EXCLUDED.updated_at
                        """
                    ),
                    {"presence_json": json.dumps(snapshot)},
                )
        finally:
            engine.dispose()
    except Exception as exc:
        logger.warning("hub_presence_write_failed error=%s", exc)


def _write_hub_browse_event(path: str, occurred_at: datetime) -> None:
    uri = os.getenv("POSTGRES_URI", "").strip()
    if not uri:
        return
    try:
        import json
        from zoneinfo import ZoneInfo

        from sqlalchemy import create_engine, text

        # One event per UTC minute + path (Orion PR #4627 r2 q7): random refs
        # could not dedupe a sitting, so ON CONFLICT never fired.
        local = occurred_at.astimezone(ZoneInfo("America/Denver"))
        day_id = local.strftime("%Y-%m-%d")
        minute_key = occurred_at.astimezone(timezone.utc).strftime("%Y%m%dT%H%M")
        path_key = (path or "_").strip()[:80] or "_"
        ref = f"{minute_key}:{path_key}"
        event_id = f"hub_browse:{ref}"
        payload = json.dumps({"path": path})
        engine = create_engine(uri, pool_pre_ping=True)
        try:
            with engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO temporal_self_event (
                            event_id, day_id, occurred_at, source_kind, source_table, source_ref,
                            subject_ref, label, payload_json
                        ) VALUES (
                            :event_id, :day_id, :occurred_at, 'hub_browse', 'hub', :source_ref,
                            'orion:hub', :label, CAST(:payload AS jsonb)
                        ) ON CONFLICT (event_id) DO NOTHING
                        """
                    ),
                    {
                        "event_id": event_id,
                        "day_id": day_id,
                        "occurred_at": occurred_at,
                        "source_ref": ref[:120],
                        "label": f"browsing {path}" if path else "browsing the Hub",
                        "payload": payload,
                    },
                )
        finally:
            engine.dispose()
    except Exception as exc:
        logger.warning("hub_browse_event_write_failed error=%s", exc)


def record_browse(path: str, now: float | None = None) -> None:
    """Record a Hub page browse ping; best-effort, never raises."""
    global _last_browse_at, _last_browse_path, _last_write_at
    try:
        ts = float(now if now is not None else time.time())
        clean = str(path or "").strip()[:240]
        with _lock:
            _last_browse_at = ts
            _last_browse_path = clean or None
            due = (ts - _last_write_at) >= _WRITE_MIN_INTERVAL_SEC
            if due:
                _last_write_at = ts
        if due:
            flag = os.getenv("HUB_PRESENCE_WRITER_ENABLED", "true").strip().lower()
            if flag not in {"0", "false", "no", "off"}:
                snapshot = presence_snapshot(ts)
                if snapshot is not None:
                    threading.Thread(
                        target=_write_snapshot_to_postgres,
                        args=(snapshot,),
                        name="hub-presence-writer",
                        daemon=True,
                    ).start()
        global _last_browse_event_at
        if ts - _last_browse_event_at >= _BROWSE_EVENT_MIN_INTERVAL_SEC:
            _last_browse_event_at = ts
            threading.Thread(
                target=_write_hub_browse_event,
                args=(clean, datetime.fromtimestamp(ts, tz=timezone.utc)),
                name="hub-browse-event",
                daemon=True,
            ).start()
    except Exception as exc:
        logger.warning("hub_presence_browse_failed error=%s", exc)


def record_turn(now: float | None = None) -> None:
    """Record one chat turn; best-effort, never raises, never blocks chat.

    The Postgres mirror runs on a daemon thread and is rate-limited to one
    write per _WRITE_MIN_INTERVAL_SEC.
    """
    global _last_write_at
    try:
        ts = float(now if now is not None else time.time())
        with _lock:
            _turn_timestamps.append(ts)
            due = (ts - _last_write_at) >= _WRITE_MIN_INTERVAL_SEC
            if due:
                _last_write_at = ts
        if not due:
            return
        # Env-first like the substrate debug routes: keeps this hot path free
        # of the full settings import. Mirrored in app.settings for compose.
        flag = os.getenv("HUB_PRESENCE_WRITER_ENABLED", "true").strip().lower()
        if flag in {"0", "false", "no", "off"}:
            return
        snapshot = presence_snapshot(ts)
        if snapshot is None:
            return
        threading.Thread(
            target=_write_snapshot_to_postgres,
            args=(snapshot,),
            name="hub-presence-writer",
            daemon=True,
        ).start()
    except Exception as exc:
        logger.warning("hub_presence_record_failed error=%s", exc)
