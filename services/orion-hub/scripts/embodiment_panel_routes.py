"""Embodiment panel: one Hub window to watch and steer the car body.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md ("Hub").
Page: static/js/embodiment-panel.js.

Routes, all under /api/embodiment:

- GET /overview: car state, lease, roam status, newest decision, counts and room sensors, in one call.
- GET /camera.jpg, GET /nav: the car's newest frame and free-floor numbers, proxied from the Pi.
- GET /moves, /decisions, /places: stored history, read-only. GET /map (body_map_routes.py): the house map.
- POST /operator: open or close the window, STOP, one jog, a label, a car-mic talk clip.
- POST /roam: start, stop or re-aim a roam as Juniper.
- GET, POST /car-door: who is at the car on this drive, and whether what is said there is kept (car_door.py).

Rules this file keeps:

- Every part of an answer says how old it is, or says it is missing and why. A part that is down is
  never shown as zero.
- The POST routes, and GET /car-door, answer only her own page. Orion's sandbox is on a Docker network and is refused,
  so nothing there can act as Juniper.
- No answer from the car within the wait is "no answer", not "failed". The car may still have done it.
- STOP is sent again and again until the car answers it, and the overview says "the car may still be
  moving" until the car took it. An open STOP is read back from its stored row after a Hub restart.
- Each press the Hub tried to send is one row in body_operator_request (embodiment_request_log.py).
- The camera shift is not calibrated, so no roam stretch gets a "the camera saw motion" verdict.
- A roam that Orion stopped is not started again unless she confirms it.
- A table the mind-side build has not created yet reads as "not_there_yet".
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Deque, Dict, List, Literal, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.resilience import run_subscription
from orion.schemas.physical_body_roam import (
    BODY_PLACE_REPLY_KIND,
    BODY_ROAM_DECISION_KIND,
    PHYSICAL_BODY_OPERATOR_REPLY_KIND,
    PHYSICAL_BODY_OPERATOR_REQUEST_KIND,
    PHYSICAL_BODY_ROAM_REQUEST_KIND,
    PHYSICAL_BODY_ROAM_STATUS_KIND,
    ROAM_MAX_SECONDS,
    ROAM_SPEED_HARD_MAX,
    ROAM_WINDOW_LEASE_PREFIX,
    ROAM_WINDOW_MAX_MIN,
    BodyPlaceReplyV1,
    BodyRoamDecisionV1,
    OperatorOp,
    PhysicalBodyOperatorReplyV1,
    PhysicalBodyOperatorRequestV1,
    PhysicalBodyRoamRequestV1,
    PhysicalBodyRoamStatusV1,
)

from . import car_door
from .docker_caller_guard import is_docker_network_caller
from .explore_talk import car_host_allowed
from .embodiment_request_log import request_log
from .physical_body_presence import physical_body_presence

logger = logging.getLogger("orion-hub.embodiment_panel")

router = APIRouter(prefix="/api/embodiment", tags=["embodiment"])

OPERATOR_REQUEST_CHANNEL = "orion:physical_body:operator_request"
OPERATOR_REPLY_CHANNEL = "orion:physical_body:operator_reply"
ROAM_REQUEST_CHANNEL = "orion:physical_body:roam:request"
ROAM_STATUS_CHANNEL = "orion:physical_body:roam:status"
DECISION_CHANNEL = "orion:body_roam:decision"
PLACE_REPLY_CHANNEL = "orion:body_place:reply"
# The house map's numbers for one look. Kept in the database until Orion forgets the place, never shown or logged.
NEVER_SENT = {"look_embedding", "embedding_model"}

CSRF_HEADER_VALUE = "orion-hub"  # same value as rest mode: only Hub's own page sends it
REPLY_WAIT_S = 3.0
REPLY_WAIT_MAX_S = 26.0
# The Pi sends a roam status about once a second while a window is open.
ROAM_STATUS_LIVE_S = 5.0
DECISION_RING_MAX = 40
PI_TIMEOUT_S = 1.5
PI_CONNECT_TIMEOUT_S = 0.8
# httpx times each read, not the whole answer: a car that drips bytes would hold a request open for good.
PI_TOTAL_TIMEOUT_S = 4.0
PI_FRAME_MAX_BYTES = 4 * 1024 * 1024
PI_NAV_MAX_BYTES = 64 * 1024
DB_PART_TTL_S = 5.0
ROOM_TIMEOUT_S = 3.0
# STOP goes out again this often until the car answers, for this long. A STOP is safe to repeat. After 10 s
# with no bus the car ends its own roam (BUS_LOST_S in orion-body-runtime), so more sends add nothing.
STOP_RESEND_S = 0.5
STOP_WAIT_S = 10.0
RESTORE_WAIT_S = 5.0
RESTORE_RETRY_S = (2.0, 5.0, 15.0, 30.0)
ORION_STOPPED = "stopped_by_orion"
NO_ANSWER = "No answer from the car. It may or may not have done it."
STOP_NO_ANSWER = "No answer from the car. It may still be moving. Use the remote."


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _utc(dt: datetime) -> datetime:
    """The same instant in UTC. Times are sorted as ISO text here, which is only right in one zone."""
    return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _age_s(at: Optional[datetime], now: datetime) -> Optional[float]:
    return None if at is None else max(0.0, (_utc(now) - _utc(at)).total_seconds())


# --------------------------------------------------------------------------------------
# Live cache: newest roam status, newest decisions, and answers to her requests.
# --------------------------------------------------------------------------------------


class RoamPanelCache:
    """What the Hub last heard on the roam channels. In memory, thread-safe.

    It also holds the waiters: a route that sent a request waits here for the message that
    carries the same request_id.
    """

    def __init__(self, *, clock: Optional[Callable[[], datetime]] = None, max_decisions: int = DECISION_RING_MAX) -> None:
        self._clock = clock or _utcnow
        self._lock = threading.Lock()
        self._status: Optional[PhysicalBodyRoamStatusV1] = None
        self._status_received_at: Optional[datetime] = None
        self._last_end: Optional[Dict[str, Any]] = None
        self._last_reply: Optional[PhysicalBodyOperatorReplyV1] = None
        self._last_reply_at: Optional[datetime] = None
        # The pace speeds the car said it uses (open_window answer), with what it learned applied.
        self._paces: Optional[Dict[str, int]] = None
        self._paces_at: Optional[datetime] = None
        self._decisions: Deque[BodyRoamDecisionV1] = deque(maxlen=int(max_decisions))
        self._decision_received_at: Optional[datetime] = None
        # Her newest STOP, until the car says its motors are at zero after it.
        self._stop: Optional[Dict[str, Any]] = None
        # True while the stored rows could not be read after a start, so nobody knows if a STOP is open.
        self._stop_unread = False
        # Told, outside the lock, each time the car took a STOP or stood still after one.
        self.on_stop_change: Optional[Callable[[Dict[str, Any]], None]] = None
        self._waiters: Dict[str, "asyncio.Future[Any]"] = {}
        self.received_count = 0
        self.invalid_count = 0
        self._bus: Any = None
        self._task: Optional[asyncio.Task] = None
        self._restore: Optional[asyncio.Task] = None

    # --- ingest (pure; tests call these directly) ---

    def ingest_status(self, payload: Any, *, received_at: Optional[datetime] = None) -> bool:
        status = self._valid(PhysicalBodyRoamStatusV1, payload, "roam_status")
        if status is None:
            return False
        changed: Optional[Dict[str, Any]] = None
        with self._lock:
            self._status_received_at = received_at or self._clock()
            if self._status is None or _utc(status.observed_at) >= _utc(self._status.observed_at):
                self._status = status
            stop = self._stop
            # Only a line that came after the car took the STOP counts. The car sends its answers and its
            # status lines in one queue, so the order here is the order there. A zero before that proves
            # nothing: during a jog the status says 0 too.
            if stop is not None and stop["state"] == "taken":
                if status.left == 0 and status.right == 0:
                    stop.update(state="stopped", stopped_at=self._status_received_at)
                    changed = dict(stop)
                else:
                    stop["power_after"] = True
            if status.phase == "ended" and status.ended_reason is not None:
                end = {"roam_id": status.roam_id, "reason": status.ended_reason,
                       "at": _utc(status.observed_at).isoformat(), "started_by": status.started_by,
                       "intent": status.intent, "source": "live"}
                if self._last_end is None or end["at"] >= self._last_end["at"]:
                    self._last_end = end
        self._tell_stop(changed)
        if status.request_id:
            self._answer(status.request_id, status)
        return True

    def ingest_reply(self, payload: Any) -> bool:
        reply = self._valid(PhysicalBodyOperatorReplyV1, payload, "operator_reply")
        if reply is None:
            return False
        paces = reply.detail.get("paces")
        changed: Optional[Dict[str, Any]] = None
        with self._lock:
            self._last_reply = reply
            self._last_reply_at = self._clock()
            stop = self._stop
            if stop is not None and stop["request_id"] == reply.request_id and stop["state"] == "unanswered" and reply.ok:
                stop.update(state="taken", taken_at=self._last_reply_at)
                changed = dict(stop)
            if isinstance(paces, dict) and paces and all(isinstance(v, int) and not isinstance(v, bool) for v in paces.values()):
                self._paces = {str(k): int(v) for k, v in paces.items()}
                self._paces_at = self._last_reply_at
        self._tell_stop(changed)
        self._answer(reply.request_id, reply)
        return True

    def ingest_decision(self, payload: Any) -> bool:
        decision = self._valid(BodyRoamDecisionV1, payload, "decision")
        if decision is None:
            return False
        with self._lock:
            if all(d.decision_id != decision.decision_id for d in self._decisions):
                self._decisions.append(decision)
                self._decision_received_at = self._clock()
        return True

    def ingest_place_reply(self, payload: Any) -> bool:
        """Orion forgot or refused a place: the live looks go. They hold captions, and nothing else would clear them
        here. All of them go, because a look can name the place in its belief too. The stored rows are still read."""
        reply = self._valid(BodyPlaceReplyV1, payload, "place_reply")
        if reply is None:
            return False
        if reply.ok and reply.done and reply.op != "unrefuse":
            with self._lock:
                self._decisions.clear()
                self._decision_received_at = None
        return True

    def _valid(self, model: Any, payload: Any, what: str) -> Any:
        with self._lock:
            self.received_count += 1
        try:
            return model.model_validate(payload)
        except (ValidationError, TypeError, ValueError) as exc:
            with self._lock:
                self.invalid_count += 1
            # Which fields, not what was in them: a planner decision can carry a look's embedding.
            why = ([(e["loc"], e["type"]) for e in exc.errors(include_url=False, include_input=False)][:5]
                   if isinstance(exc, ValidationError) else type(exc).__name__)
            logger.warning("embodiment_panel_%s_invalid dropped why=%s", what, why)
            return None

    # --- STOP ---

    def _tell_stop(self, stop: Optional[Dict[str, Any]]) -> None:
        if stop is None or self.on_stop_change is None:
            return
        try:
            self.on_stop_change(stop)
        except Exception:  # noqa: BLE001 - the record must never break the live view
            logger.warning("embodiment_stop_change_not_recorded", exc_info=True)

    def restore_stop(self, row: Dict[str, Any]) -> bool:
        """An open STOP from before the Hub restarted. False: a STOP was pressed since, and that one wins."""
        with self._lock:
            if self._stop is not None:
                return False
            self._stop = {"request_id": row["request_id"], "state": "taken" if row["taken_at"] else "unanswered",
                          "pressed_at": _utc(row["asked_at"]), "sends": int(row["sends"] or 0),
                          "taken_at": _utc(row["taken_at"]) if row["taken_at"] else None, "stopped_at": None,
                          "power_after": False, "restored": True}
            return True

    def stop_known(self) -> bool:
        with self._lock:
            return self._stop is not None

    def stop_unread(self, unread: bool) -> None:
        with self._lock:
            self._stop_unread = unread

    def stop_pressed(self, request_id: str) -> None:
        with self._lock:
            self._stop = {"request_id": request_id, "state": "unanswered", "pressed_at": self._clock(), "sends": 0,
                          "taken_at": None, "stopped_at": None, "power_after": False, "restored": False}

    def stop_sent(self, request_id: str) -> None:
        with self._lock:
            if self._stop is not None and self._stop["request_id"] == request_id:
                self._stop["sends"] += 1

    def _stop_view(self, now: datetime) -> Dict[str, Any]:
        """unanswered: the car may still be moving. taken: it said yes, no motor line heard since.
        stopped: it said yes and then reported both motors at zero. none: no STOP since the Hub started,
        and no open one stored from before. could_not_read: the stored ones could not be read, so nobody knows.
        restored: pressed before the Hub restarted; an answer that came while it was down was missed."""
        with self._lock:
            stop = dict(self._stop) if self._stop else None
            unread = self._stop_unread
        if stop is None:
            return {"state": "could_not_read" if unread else "none"}
        return {"state": stop["state"], "request_id": stop["request_id"], "sends": stop["sends"],
                "pressed_age_s": _age_s(stop["pressed_at"], now), "taken_age_s": _age_s(stop["taken_at"], now),
                "power_after": stop["power_after"], "restored": stop["restored"]}

    # --- waiters ---

    def expect(self, request_id: str) -> "asyncio.Future[Any]":
        """Call before publishing, so an answer that comes back at once is not missed."""
        future: "asyncio.Future[Any]" = asyncio.get_running_loop().create_future()
        with self._lock:
            self._waiters[request_id] = future
        return future

    def forget(self, request_id: str) -> None:
        with self._lock:
            self._waiters.pop(request_id, None)

    def _answer(self, request_id: str, message: Any) -> None:
        with self._lock:
            future = self._waiters.pop(request_id, None)
        if future is None:
            return

        def _set() -> None:
            if not future.done():
                future.set_result(message)

        try:
            future.get_loop().call_soon_threadsafe(_set)
        except RuntimeError:  # the waiter's loop is gone; nobody is waiting
            logger.debug("embodiment_panel_waiter_loop_closed request_id=%s", request_id)

    # --- read ---

    @property
    def status(self) -> Optional[PhysicalBodyRoamStatusV1]:
        with self._lock:
            return self._status

    @property
    def last_end(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._last_end) if self._last_end else None

    def decisions(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = list(self._decisions)
        rows.sort(key=lambda d: _utc(d.decided_at), reverse=True)
        # Everything the browser gets of a live decision comes from here. What a look was never leaves the Hub.
        return [d.model_dump(mode="json", exclude=NEVER_SENT) for d in rows]

    def snapshot(self, *, now: Optional[datetime] = None) -> Dict[str, Any]:
        now = now or self._clock()
        with self._lock:
            status, status_rx = self._status, self._status_received_at
            reply, reply_at = self._last_reply, self._last_reply_at
            paces, paces_at = self._paces, self._paces_at
            decision_rx = self._decision_received_at
            received, invalid = self.received_count, self.invalid_count
            # The time itself, not its text: Hub runs Python 3.10, whose fromisoformat refuses "...Z".
            newest_at = max((_utc(d.decided_at) for d in self._decisions), default=None)
        newest = self.decisions()[:1]
        if status is None:
            roam: Dict[str, Any] = {"state": "never_heard", "age_s": None, "status": None,
                                    "reason": "no roam status has reached the Hub since it started"}
        else:
            age = _age_s(status_rx, now)
            roam = {"state": "live" if age is not None and age <= ROAM_STATUS_LIVE_S else "quiet",
                    "age_s": age, "status": status.model_dump(mode="json")}
        if newest:
            decision: Dict[str, Any] = {"state": "ok", "age_s": _age_s(newest_at, now),
                                        "heard_age_s": _age_s(decision_rx, now), "decision": newest[0]}
        else:
            decision = {"state": "never_heard", "age_s": None, "decision": None,
                        "reason": "no planner decision has reached the Hub since it started"}
        answer: Dict[str, Any] = {"state": "never_heard", "age_s": None, "reply": None}
        if reply is not None:
            answer = {"state": "ok", "age_s": _age_s(reply_at, now), "reply": reply.model_dump(mode="json")}
        in_use: Dict[str, Any] = {"state": "never_heard", "age_s": None, "paces": None,
                                  "reason": "the car says them when a window opens; none has opened since the Hub started"}
        if paces is not None:
            in_use = {"state": "ok", "age_s": _age_s(paces_at, now), "paces": paces}
        return {"roam": roam, "decision": decision, "last_car_answer": answer, "paces_in_use": in_use,
                "stop": self._stop_view(now),
                "received_count": received, "invalid_count": invalid}

    # --- bus ---

    async def start(self, bus: Any) -> None:
        if self._task and not self._task.done():
            return
        self._bus = bus
        self._task = asyncio.create_task(self._run(), name="hub-embodiment-panel")
        self._restore = asyncio.create_task(_restore_open_stop(self), name="hub-embodiment-open-stop")

    async def stop(self) -> None:
        if self._restore and not self._restore.done():
            self._restore.cancel()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def _run(self) -> None:
        if not self._bus:
            return
        channels = [ROAM_STATUS_CHANNEL, OPERATOR_REPLY_CHANNEL, DECISION_CHANNEL, PLACE_REPLY_CHANNEL]
        logger.info("Subscribing to roam channels: %s", " ".join(channels))
        await run_subscription(
            self._bus, channels, self._handle_message,
            stop_event=None, name="hub.embodiment_panel",
        )

    def _handle_message(self, msg: Dict[str, Any]) -> None:
        try:
            channel = msg.get("channel")
            if isinstance(channel, bytes):
                channel = channel.decode("utf-8", "replace")
            decoded = self._bus.codec.decode(msg.get("data"))
            if not decoded.ok:
                with self._lock:
                    self.received_count += 1
                    self.invalid_count += 1
                logger.warning("embodiment_panel_envelope_invalid dropped channel=%s", channel)
                return
            env = decoded.envelope
            kind = getattr(env, "kind", None)
            if channel == ROAM_STATUS_CHANNEL or kind == PHYSICAL_BODY_ROAM_STATUS_KIND:
                self.ingest_status(env.payload)
            elif channel == OPERATOR_REPLY_CHANNEL or kind == PHYSICAL_BODY_OPERATOR_REPLY_KIND:
                self.ingest_reply(env.payload)
            elif channel == DECISION_CHANNEL or kind == BODY_ROAM_DECISION_KIND:
                self.ingest_decision(env.payload)
            elif channel == PLACE_REPLY_CHANNEL or kind == BODY_PLACE_REPLY_KIND:
                self.ingest_place_reply(env.payload)
        except Exception:  # noqa: BLE001 - a bad message must never take the Hub down
            logger.warning("embodiment_panel_handle_failed", exc_info=True)


async def _restore_open_stop(cache: RoamPanelCache) -> None:
    """Bring back an open STOP from before this start. Tries until the table was read or a new STOP is pressed."""
    global _stop_row
    for wait_s in itertools.chain(RESTORE_RETRY_S, itertools.repeat(RESTORE_RETRY_S[-1])):
        if cache.stop_known():
            return
        try:
            row = await asyncio.wait_for(
                asyncio.to_thread(request_log.open_stop, now=_utcnow(), max_age=timedelta(minutes=ROAM_WINDOW_MAX_MIN)),
                timeout=RESTORE_WAIT_S)
        except Exception as exc:  # noqa: BLE001 - the database may come up after the Hub
            cache.stop_unread(True)
            logger.warning("embodiment_open_stop_not_read error=%s retry_s=%s", type(exc).__name__, wait_s)
            await asyncio.sleep(wait_s)
            continue
        cache.stop_unread(False)
        if row is not None and cache.restore_stop(row):
            _stop_row = row
            logger.warning("embodiment_open_stop_restored request_id=%s asked_at=%s", row["request_id"], row["asked_at"])
        return


# The row of her newest STOP, so that what the car says later lands in the same row.
_stop_row: Optional[Dict[str, Any]] = None


def _record_stop_change(stop: Dict[str, Any]) -> None:
    row = _stop_row
    if row is None or row["request_id"] != stop["request_id"]:
        return
    row.update(taken_at=stop["taken_at"], stopped_at=stop["stopped_at"])
    request_log.save(row)


# One process-wide cache; started from scripts/main.py startup.
roam_panel_cache = RoamPanelCache()
roam_panel_cache.on_stop_change = _record_stop_change


# --------------------------------------------------------------------------------------
# Seams the tests replace.
# --------------------------------------------------------------------------------------


def _bus() -> Any:
    from . import main

    bus = getattr(main, "bus", None)
    if bus is None or not getattr(bus, "enabled", False):
        return None
    return bus


def _source_ref() -> ServiceRef:
    try:
        from scripts.settings import settings

        return ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION, node=settings.NODE_NAME)
    except Exception:  # noqa: BLE001 - settings env not loaded (bare test process)
        return ServiceRef(name="orion-hub", version="0", node="athena")


def _retina_url() -> str:
    from scripts.settings import settings

    return str(settings.HUB_BODY_RETINA_URL).rstrip("/")


def _engine() -> Any:
    from .pg_engine import get_engine

    return get_engine()


_http_client: Any = None


def _http() -> Any:
    global _http_client
    if _http_client is None:
        import httpx

        _http_client = httpx.AsyncClient(timeout=httpx.Timeout(PI_TIMEOUT_S, connect=PI_CONNECT_TIMEOUT_S))
    return _http_client


def _only_her_page(request: Request, x_requested_with: Optional[str]) -> None:
    # Orion's turn sandbox can reach this Hub and can set any header. What these routes do is done as Juniper.
    if is_docker_network_caller(getattr(request.client, "host", None)):
        raise HTTPException(403, "embodiment_panel_answers_only_the_hub_page")
    if x_requested_with != CSRF_HEADER_VALUE or "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(403, "embodiment_panel_requires_hub_page")


# --------------------------------------------------------------------------------------
# Stored history (Postgres, read-only).
# --------------------------------------------------------------------------------------

_tables_seen: set[str] = set()


def _has_table(engine: Any, name: str) -> bool:
    """True once the table exists. A table never goes away, so only a yes is remembered."""
    if name in _tables_seen:
        return True
    from sqlalchemy import inspect

    if inspect(engine).has_table(name):
        _tables_seen.add(name)
        return True
    return False


def _has_refusals(engine: Any) -> bool:
    """True once a look's row can say that Orion refused the place (manual_migration_body_house_map_v1.sql)."""
    key = "body_roam_decision.place_refused"
    if key not in _tables_seen:
        from sqlalchemy import inspect

        if any(c["name"] == "place_refused" for c in inspect(engine).get_columns("body_roam_decision")):
            _tables_seen.add(key)
    return key in _tables_seen


def _json(value: Any) -> Any:
    if isinstance(value, (str, bytes)):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def _ts(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return _utc(value)
    try:
        return _utc(datetime.fromisoformat(str(value).replace("Z", "+00:00")))
    except ValueError:
        return None


def _iso(value: Any) -> Optional[str]:
    at = _ts(value)
    return at.isoformat() if at else None


def _read(table: str, sql: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Run one read. The answer always names its state: ok, not_there_yet, no_database or unreadable.
    {refused} in the SQL is the column that says a look was refused, or NULL while the database has no such column."""
    try:
        engine = _engine()
        if engine is None:
            return {"state": "no_database", "reason": "the Hub has no database address", "rows": []}
        if not _has_table(engine, table):
            return {"state": "not_there_yet", "reason": f"the table {table} does not exist yet", "rows": []}
        from sqlalchemy import text

        if "{refused}" in sql:
            sql = sql.replace("{refused}", "place_refused" if _has_refusals(engine) else "CAST(NULL AS boolean)")
        with engine.connect() as conn:
            if engine.dialect.name == "postgresql":
                conn.execute(text("SET LOCAL statement_timeout = '5s'"))
            rows = [dict(r._mapping) for r in conn.execute(text(sql), params)]
        return {"state": "ok", "rows": rows}
    except Exception as exc:  # noqa: BLE001 - history is a view; a failed read is shown, not raised
        logger.warning("embodiment_panel_read_failed table=%s error=%s", table, type(exc).__name__, exc_info=True)
        return {"state": "unreadable", "reason": f"could not read {table} ({type(exc).__name__})", "rows": []}


ACTION_SQL = """
SELECT action_id, source, who, status, reason, requested, applied, motion_observed, witness_reason, why,
       human_label, demo_kind, started_at, ended_at, stored_at
FROM embodied_action
WHERE COALESCE(ended_at, started_at, stored_at) < :before
ORDER BY COALESCE(ended_at, started_at, stored_at) DESC
LIMIT :limit
"""

SEGMENT_SQL = """
SELECT segment_id, roam_id, seq_no, started_by, intent, why, started_at, ended_at, speed_ceiling, trace,
       driven_share, shift_px_total, stuck_count, escapes, roam_ended_reason
FROM embodied_roam_segment
WHERE ended_at < :before
ORDER BY ended_at DESC
LIMIT :limit
"""

DECISION_SQL = """
SELECT decision_id, roam_id, decided_at, intent, look_sha256, look_taken_at, caption, place_id, place_is_new,
       options, chosen_by, chosen, probabilities, kev_latency_ms, bias, pace, outcome, timings_ms,
       {refused} AS place_refused
FROM body_roam_decision
ORDER BY decided_at DESC
LIMIT :limit
"""

PLACE_SQL = """
SELECT place_id, first_seen_at, last_seen_at, visits, caption, sample_look_sha256
FROM body_place
ORDER BY last_seen_at DESC
LIMIT :limit
"""

LAST_END_SQL = """
SELECT roam_id, roam_ended_reason, ended_at, started_by, intent
FROM embodied_roam_segment
WHERE roam_ended_reason IS NOT NULL
ORDER BY ended_at DESC
LIMIT 1
"""


def _first_int(source: Any, key: str) -> Optional[int]:
    value = source.get(key) if isinstance(source, dict) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    return None


def _chooser(row: Dict[str, Any]) -> Optional[str]:
    """Who chose a stored single move. None: the row does not say."""
    if row.get("demo_kind"):
        return "remote"
    if row.get("source") == "orion" or row.get("who") == "orion":
        return "orion"
    return row.get("who") or row.get("source") or None


def action_view(row: Dict[str, Any]) -> Dict[str, Any]:
    requested, applied = _json(row.get("requested")), _json(row.get("applied"))
    started, ended = _ts(row.get("started_at")), _ts(row.get("ended_at"))
    at = ended or started or _ts(row.get("stored_at"))
    duration_ms = int((ended - started).total_seconds() * 1000) if started and ended else None
    return {
        "kind": "move", "id": row.get("action_id"), "at": at.isoformat() if at else None,
        "started_at": _iso(started), "ended_at": _iso(ended), "duration_ms": duration_ms,
        "chooser": _chooser(row), "source": row.get("source"), "who": row.get("who"),
        "status": row.get("status"), "reason": row.get("reason"), "why": row.get("why"),
        # Key names as orion-sql-writer stores them (checked against live rows 2026-12-25).
        "asked_left": _first_int(requested, "left"), "asked_right": _first_int(requested, "right"),
        "asked_ms": _first_int(requested, "ttl_ms"),
        "left": _first_int(applied, "left"), "right": _first_int(applied, "right"),
        # None means the camera gave no verdict. witness_reason says why.
        "camera_saw_motion": row.get("motion_observed") if row.get("motion_observed") is None else bool(row.get("motion_observed")),
        "witness_reason": row.get("witness_reason"), "label": row.get("human_label"),
        "remote_demo": row.get("demo_kind"),
    }


def segment_view(row: Dict[str, Any]) -> Dict[str, Any]:
    started, ended = _ts(row.get("started_at")), _ts(row.get("ended_at"))
    trace = _json(row.get("trace"))
    peak: Optional[int] = None
    if isinstance(trace, list) and trace:
        speeds = [abs(int(v)) for sample in trace if isinstance(sample, list) and len(sample) >= 3 for v in sample[1:3]]
        peak = max(speeds) if speeds else None
    shift = row.get("shift_px_total")
    return {
        "kind": "roam", "id": row.get("segment_id"), "roam_id": row.get("roam_id"), "seq_no": row.get("seq_no"),
        "at": _iso(ended), "started_at": _iso(started), "ended_at": _iso(ended),
        "duration_ms": int((ended - started).total_seconds() * 1000) if started and ended else None,
        "chooser": row.get("started_by"), "intent": row.get("intent"), "why": row.get("why"),
        "speed_ceiling": row.get("speed_ceiling"), "speed_peak": peak,
        "driven_share": row.get("driven_share"), "shift_px_total": shift,
        # No verdict. The shift is a sum with no strength and no calibration: live rows show 33 px at a
        # strength of 0.04 (2026-12-25). The number is shown; what it means is not known until labels exist.
        "camera_saw_motion": None, "witness_reason": "uncalibrated" if shift is not None else "not_measured",
        "stuck_count": row.get("stuck_count"), "escapes": row.get("escapes"),
        "roam_ended_reason": row.get("roam_ended_reason"), "label": None,
    }


def _part(read: Dict[str, Any]) -> Dict[str, Any]:
    out = {"state": read["state"]}
    if read.get("reason"):
        out["reason"] = read["reason"]
    return out


def read_moves(*, limit: int, before: Optional[datetime]) -> Dict[str, Any]:
    params = {"before": before or (_utcnow() + timedelta(days=1)), "limit": int(limit)}
    actions = _read("embodied_action", ACTION_SQL, params)
    segments = _read("embodied_roam_segment", SEGMENT_SQL, params)
    rows = [action_view(r) for r in actions["rows"]] + [segment_view(r) for r in segments["rows"]]
    rows = [r for r in rows if r["at"]]
    rows.sort(key=lambda r: r["at"], reverse=True)
    rows = rows[: int(limit)]
    return {
        "moves": rows,
        "parts": {"single_moves": _part(actions), "roam_segments": _part(segments)},
        "next_before": rows[-1]["at"] if len(rows) == int(limit) else None,
    }


def decision_row_view(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    for key in ("options", "probabilities", "timings_ms"):
        out[key] = _json(out.get(key))
    for key in ("decided_at", "look_taken_at"):
        out[key] = _iso(out.get(key))
    return out


def read_decisions(*, limit: int) -> Dict[str, Any]:
    stored = _read("body_roam_decision", DECISION_SQL, {"limit": int(limit)})
    rows = [decision_row_view(r) for r in stored["rows"]]
    seen = {r["decision_id"] for r in rows}
    # One time form for both kinds: a stored time ends in +00:00, a live one in Z.
    live = [{**d, "decided_at": _iso(d["decided_at"]), "look_taken_at": _iso(d["look_taken_at"])}
            for d in roam_panel_cache.decisions() if d["decision_id"] not in seen]
    merged = sorted(rows + live, key=lambda d: str(d.get("decided_at") or ""), reverse=True)[: int(limit)]
    return {"decisions": merged, "parts": {"stored": _part(stored), "live": {"state": "ok", "count": len(live)}}}


def read_places(*, limit: int) -> Dict[str, Any]:
    stored = _read("body_place", PLACE_SQL, {"limit": int(limit)})
    count = _read("body_place", "SELECT count(*) AS n FROM body_place", {})
    places = [{**r, "first_seen_at": _iso(r.get("first_seen_at")), "last_seen_at": _iso(r.get("last_seen_at"))}
              for r in stored["rows"]]
    return {**_part(stored), "count": int(count["rows"][0]["n"]) if count["state"] == "ok" and count["rows"] else None,
            "places": places}


def _count(table: str, column: str, since: datetime) -> Dict[str, Any]:
    read = _read(table, f"SELECT count(*) AS n FROM {table} WHERE {column} >= :since", {"since": since})
    return {**_part(read), "n": int(read["rows"][0]["n"]) if read["state"] == "ok" and read["rows"] else None}


def _count_looks(since: datetime) -> Dict[str, Any]:
    """The looks of a day, and how many of them were at a place Orion refused: those describe nothing. refused is None
    while the database cannot say."""
    read = _read("body_roam_decision", "SELECT count(*) AS n, "
                 "sum(CASE WHEN {refused} THEN 1 ELSE 0 END) AS refused FROM body_roam_decision WHERE decided_at >= :since",
                 {"since": since})
    row = read["rows"][0] if read["state"] == "ok" and read["rows"] else None
    known = row is not None and "body_roam_decision.place_refused" in _tables_seen
    return {**_part(read), "n": int(row["n"]) if row else None, "refused": int(row["refused"] or 0) if known else None}


_db_parts: Dict[str, Any] = {"at": 0.0, "value": None}
_db_parts_lock = threading.Lock()


def read_db_parts(*, now: datetime, mono: Callable[[], float] = time.monotonic) -> Dict[str, Any]:
    """The stored parts of the overview. Read at most every few seconds, because the page asks often.

    One reader at a time: callers that arrive during a slow read wait for its answer and do not start
    their own, so a slow database cannot fill the thread pool with the same eight queries.
    """
    if _db_parts["value"] is not None and mono() - _db_parts["at"] < DB_PART_TTL_S:
        return _db_parts["value"]
    with _db_parts_lock:
        if _db_parts["value"] is not None and mono() - _db_parts["at"] < DB_PART_TTL_S:
            return _db_parts["value"]
        return _read_db_parts_now(now=now, mono=mono)


def _read_db_parts_now(*, now: datetime, mono: Callable[[], float]) -> Dict[str, Any]:
    since = now - timedelta(hours=24)
    newest = read_moves(limit=1, before=None)
    end = _read("embodied_roam_segment", LAST_END_SQL, {})
    places = _read("body_place", "SELECT count(*) AS n FROM body_place", {})
    value = {
        "last_move": {"parts": newest["parts"], "move": newest["moves"][0] if newest["moves"] else None},
        "last_end": {**_part(end), "end": ({
            "roam_id": end["rows"][0].get("roam_id"), "reason": end["rows"][0].get("roam_ended_reason"),
            "at": _iso(end["rows"][0].get("ended_at")), "started_by": end["rows"][0].get("started_by"),
            "intent": end["rows"][0].get("intent"), "source": "stored",
        } if end["rows"] else None)},
        "counts": {
            "window_hours": 24,
            "single_moves": _count("embodied_action", "stored_at", since),
            "roam_segments": _count("embodied_roam_segment", "ended_at", since),
            "decisions": _count_looks(since),
            "places": {**_part(places), "n": int(places["rows"][0]["n"]) if places["state"] == "ok" and places["rows"] else None},
        },
    }
    _db_parts.update(at=mono(), value=value)
    return value


def _reset_for_tests() -> None:
    _tables_seen.clear()
    _db_parts.update(at=0.0, value=None)


async def last_roam_end(*, now: Optional[datetime] = None) -> Dict[str, Any]:
    """How the last roam ended: what the Hub heard live, else the newest stored segment that ended a roam."""
    live = roam_panel_cache.last_end
    stored = (await asyncio.to_thread(read_db_parts, now=now or _utcnow()))["last_end"]
    candidates = [e for e in (live, stored.get("end")) if e and e.get("at")]
    if not candidates:
        # could_not_read: the Hub cannot tell whether a roam ended, or how. That is not the same as "no roam
        # has ever ended", and a start must not treat it as such. A missing table counts too: a roam can
        # have run with nothing to store it, and a Hub restart forgets what was heard live.
        return {"state": "not_known", "reason": f"nothing heard live; stored history: {stored['state']}", "end": None,
                "could_not_read": stored["state"] != "ok"}
    return {"state": "ok", "end": max(candidates, key=lambda e: e["at"]), "could_not_read": False}


# --------------------------------------------------------------------------------------
# Overview.
# --------------------------------------------------------------------------------------


def lease_view(car: Dict[str, Any], roam: Dict[str, Any], now: datetime) -> Dict[str, Any]:
    """The lease on the car: a window opened from this panel, or a session armed at the car."""
    session = (car.get("state") or {}).get("orion_session")
    status = (roam.get("status") or {}) if roam.get("state") == "live" else {}
    if session:
        expires = _ts(session.get("expires_at"))
        left = None if expires is None or session.get("status") == "ended" else max(0.0, (expires - _utc(now)).total_seconds())
        return {
            "state": "ok" if car.get("status") == "live" else "old",
            "kind": "window" if str(session.get("lease_id", "")).startswith(ROAM_WINDOW_LEASE_PREFIX) else "session",
            "lease_id": session.get("lease_id"), "who": session.get("who"), "status": session.get("status"),
            "expires_at": session.get("expires_at"), "seconds_left": left, "ended_reason": session.get("ended_reason"),
            "moves_used": session.get("moves_used"), "moves_max": session.get("moves_max"),
            "speed_ceiling": status.get("speed_ceiling") if status.get("lease_id") == session.get("lease_id") else None,
            "source": "car state", "car_age_s": car.get("age_s"),
        }
    if status.get("lease_id"):
        expires = _ts(status.get("window_expires_at"))
        return {
            "state": "ok", "kind": "window", "lease_id": status["lease_id"], "who": None, "status": "live",
            "expires_at": status.get("window_expires_at"),
            "seconds_left": None if expires is None else max(0.0, (expires - _utc(now)).total_seconds()),
            "ended_reason": None, "speed_ceiling": status.get("speed_ceiling"), "source": "roam status",
            "car_age_s": roam.get("age_s"),
        }
    if car.get("status") == "never_published":
        return {"state": "not_known", "reason": "the car has not been heard from"}
    return {"state": "none", "reason": "no window is open and no session is armed"}


def window_lease_id(car: Dict[str, Any], roam: Dict[str, Any], now: datetime) -> Optional[str]:
    """The live window lease a roam can run in, or None. A session armed at the car is not one."""
    lease = lease_view(car, roam, now)
    if lease.get("state") != "ok" or lease.get("kind") != "window" or lease.get("status") != "live":
        return None
    if lease.get("seconds_left") is not None and lease["seconds_left"] <= 0:
        return None
    return lease.get("lease_id")


def pace_speeds() -> Dict[str, Any]:
    """The speeds the car's table maps words to, for the marks on the ceiling slider.

    ROAM_PACE_SPEEDS comes with the car-side build. Until it is merged only the two single-move
    speeds are known, and the answer says so.
    """
    try:
        from orion.embodiment import body_motion_table as table
    except Exception as exc:  # noqa: BLE001
        return {"state": "missing", "reason": f"speed table not importable ({type(exc).__name__})", "marks": []}
    paces = getattr(table, "ROAM_PACE_SPEEDS", None)
    if isinstance(paces, dict) and paces:
        return {"state": "ok", "source": "roam pace table",
                "marks": [{"word": str(k), "speed": int(v)} for k, v in paces.items()]}
    return {"state": "single_move_only", "reason": "the roam pace table is not in this build yet",
            "source": "single-move table",
            "marks": [{"word": "low", "speed": int(table.LOW_SPEED)}, {"word": "medium", "speed": int(table.MEDIUM_SPEED)}]}


async def _room(read: Callable[[], Awaitable[Any]]) -> Dict[str, Any]:
    try:
        return {"state": "ok", "reading": await asyncio.wait_for(read(), timeout=ROOM_TIMEOUT_S)}
    except Exception as exc:  # noqa: BLE001 - one room being down must not blank the others
        return {"state": "unreachable", "reason": f"could not read it ({type(exc).__name__})", "reading": None}


async def _read_cabinet() -> Any:
    from .cabinet_sensors_routes import api_cabinet_sensors_latest

    return await asyncio.to_thread(api_cabinet_sensors_latest)


async def _read_sound() -> Any:
    from .cabinet_ambient_routes import api_cabinet_ambient_latest

    return await asyncio.to_thread(api_cabinet_ambient_latest)


async def _read_cooling() -> Any:
    from .cabinet_cooling_routes import api_cabinet_cooling_latest

    return await api_cabinet_cooling_latest()


async def _read_office() -> Any:
    from .office_env_routes import api_office_env_latest

    return await api_office_env_latest()


async def _read_closet() -> Any:
    from .closet_env_routes import api_closet_env_latest

    return await api_closet_env_latest()


ROOM_READERS: Dict[str, Callable[[], Awaitable[Any]]] = {
    "cabinet": _read_cabinet, "cabinet_sound": _read_sound, "cabinet_cooling": _read_cooling,
    "office": _read_office, "closet": _read_closet,
}


async def build_overview(*, now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or _utcnow()
    car = physical_body_presence.snapshot(now=now)
    outcomes = car.pop("outcomes", [])
    live = roam_panel_cache.snapshot(now=now)
    names = list(ROOM_READERS)
    rooms, stored = await asyncio.gather(
        asyncio.gather(*(_room(ROOM_READERS[name]) for name in names)),
        asyncio.to_thread(read_db_parts, now=now),
    )
    end = await last_roam_end(now=now)
    last_move = stored["last_move"]["move"]
    return {
        "now": _utc(now).isoformat(),
        "car": {**car, "recent_outcomes": outcomes},
        "lease": lease_view(car, live["roam"], now),
        "roam": live["roam"],
        "last_roam_end": end,
        "orion_stopped_last_roam": bool(end["end"] and end["end"].get("reason") == ORION_STOPPED),
        "last_roam_end_unreadable": bool(end.get("could_not_read")),
        "decision": live["decision"],
        "last_car_answer": live["last_car_answer"],
        "paces_in_use": live["paces_in_use"],
        "stop": live["stop"],
        "last_move": {"parts": stored["last_move"]["parts"], "move": last_move,
                      "age_s": _age_s(_ts(last_move["at"]), now) if last_move else None},
        "counts": stored["counts"],
        "rooms": dict(zip(names, rooms)),
        "pace_speeds": pace_speeds(),
        "limits": {"speed_max": ROAM_SPEED_HARD_MAX, "window_max_min": ROAM_WINDOW_MAX_MIN,
                   "roam_max_seconds": ROAM_MAX_SECONDS},
        "bus": {"state": "ok" if _bus() is not None else "down",
                "heard": live["received_count"], "dropped_invalid": live["invalid_count"]},
    }


@router.get("/overview")
async def embodiment_overview() -> Dict[str, Any]:
    return await build_overview()


# --------------------------------------------------------------------------------------
# The car's own camera, proxied from the Pi.
# --------------------------------------------------------------------------------------


def _unreachable(what: str, exc: Exception) -> Dict[str, Any]:
    return {"state": "unreachable", "reason": f"{what} not reachable ({type(exc).__name__})"}


class _TooBig(Exception):
    pass


async def _pi_get(path: str, *, max_bytes: int) -> tuple[int, Any, bytes]:
    """One GET to the car: (status, headers, body). At most max_bytes are read and the whole call has one
    deadline. The address comes from settings only; no part of it comes from the caller."""

    async def fetch() -> tuple[int, Any, bytes]:
        async with _http().stream("GET", f"{_retina_url()}{path}") as resp:
            chunks: List[bytes] = []
            size = 0
            if resp.status_code == 200:
                async for chunk in resp.aiter_bytes():
                    size += len(chunk)
                    if size > max_bytes:
                        raise _TooBig()
                    chunks.append(chunk)
            return resp.status_code, resp.headers, b"".join(chunks)

    return await asyncio.wait_for(fetch(), timeout=PI_TOTAL_TIMEOUT_S)


@router.get("/camera.jpg")
async def embodiment_camera() -> Response:
    no_store = {"Cache-Control": "no-store"}
    try:
        code, pi_headers, content = await _pi_get("/frame.jpg", max_bytes=PI_FRAME_MAX_BYTES)
    except _TooBig:
        return JSONResponse({"state": "no_frame", "reason": f"the car's picture was over {PI_FRAME_MAX_BYTES} bytes"},
                            status_code=502, headers=no_store)
    except Exception as exc:  # noqa: BLE001 - the Pi is off, asleep or away: say so
        return JSONResponse(_unreachable("camera", exc), status_code=503, headers=no_store)
    if code != 200 or not content:
        return JSONResponse({"state": "no_frame", "reason": f"the car answered HTTP {code} with no picture"},
                            status_code=502, headers=no_store)
    # Served from the Hub's own origin: only ever as a picture, whatever type the car names.
    kind = str(pi_headers.get("content-type", "")).split(";")[0].strip().lower()
    headers = {**no_store, "X-Content-Type-Options": "nosniff"}
    if pi_headers.get("X-Frame-Ts"):
        headers["X-Frame-Ts"] = pi_headers["X-Frame-Ts"]
    return Response(content=content, media_type=kind if kind in ("image/jpeg", "image/png", "image/webp") else "image/jpeg",
                    headers=headers)


@router.get("/nav")
async def embodiment_nav() -> Dict[str, Any]:
    try:
        code, _, content = await _pi_get("/nav", max_bytes=PI_NAV_MAX_BYTES)
    except _TooBig:
        return {"state": "unreadable", "reason": f"the car's answer was over {PI_NAV_MAX_BYTES} bytes"}
    except Exception as exc:  # noqa: BLE001
        return _unreachable("camera", exc)
    if code != 200:
        return {"state": "no_answer", "reason": f"the car answered HTTP {code}"}
    try:
        nav = json.loads(content)
    except ValueError:
        return {"state": "unreadable", "reason": "the car's answer was not JSON"}
    if not isinstance(nav, dict):
        return {"state": "unreadable", "reason": "the car's answer was not an object"}
    return {"state": "ok", "nav": nav}


# --------------------------------------------------------------------------------------
# History routes.
# --------------------------------------------------------------------------------------


@router.get("/moves")
async def embodiment_moves(limit: int = Query(50, ge=1, le=200), before: Optional[str] = Query(None)) -> Dict[str, Any]:
    cut = _ts(before) if before else None
    if before and cut is None:
        raise HTTPException(422, "before must be a time like 2026-12-25T12:00:00Z")
    return await asyncio.to_thread(read_moves, limit=limit, before=cut)


@router.get("/decisions")
async def embodiment_decisions(limit: int = Query(20, ge=1, le=100)) -> Dict[str, Any]:
    return await asyncio.to_thread(read_decisions, limit=limit)


@router.get("/places")
async def embodiment_places(limit: int = Query(30, ge=1, le=200)) -> Dict[str, Any]:
    return await asyncio.to_thread(read_places, limit=limit)


# --------------------------------------------------------------------------------------
# Her buttons.
# --------------------------------------------------------------------------------------


class OperatorBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: OperatorOp
    minutes: Optional[int] = None
    speed_ceiling: Optional[int] = None
    left: Optional[int] = None
    right: Optional[int] = None
    duration_ms: Optional[int] = None
    action_id: Optional[str] = None
    label: Optional[str] = None
    talk_seconds: Optional[float] = None


class RoamBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    op: Literal["start", "stop", "set_intent"]
    intent: Optional[str] = Field(default=None, max_length=280)
    why: Optional[str] = Field(default=None, max_length=280)
    max_seconds: Optional[int] = None
    # Required to start again after Orion stopped the last roam.
    confirm_orion_stopped: bool = False


class CarDoorBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drive: str = Field(min_length=1, max_length=200)    # the drive the page showed: an old page must not choose for the next one
    who: Optional[Literal["just_me", "name", "unknown"]] = None
    name: Optional[str] = Field(default=None, max_length=80)
    keep: Optional[bool] = None


def _plain(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'request'}: {e['msg']}" for e in exc.errors())


async def _send_and_wait(channel: str, kind: str, message: BaseModel, *, request_id: str, corr: str,
                         wait_s: float) -> Any:
    """Publish one request and wait for the message with its request_id. None: nothing came in time."""
    bus = _bus()
    if bus is None:
        raise HTTPException(503, "Nothing was sent: the Hub is not connected to the bus.")
    waiter = roam_panel_cache.expect(request_id)
    try:
        try:
            await bus.publish(channel, BaseEnvelope(kind=kind, source=_source_ref(), correlation_id=corr,
                                                    payload=message.model_dump(mode="json")))
        except Exception as exc:  # noqa: BLE001 - it may or may not have left
            logger.warning("embodiment_panel_publish_failed channel=%s request_id=%s error=%s", channel, request_id,
                           type(exc).__name__)
            raise HTTPException(503, f"The request may not have been sent ({type(exc).__name__}). "
                                     f"Use the remote to stop the car if it is moving.") from exc
        try:
            return await asyncio.wait_for(waiter, timeout=wait_s)
        except (asyncio.TimeoutError, TimeoutError):
            return None
    finally:
        roam_panel_cache.forget(request_id)


async def _send_stop_until_answered(message: PhysicalBodyOperatorRequestV1, *,
                                    on_sent: Optional[Callable[[int], None]] = None) -> Any:
    """Publish her STOP again and again, under one request_id, until the car answers or STOP_WAIT_S passes.

    A failed publish is tried again too. None: it went out at least once and nothing came back.
    """
    bus = _bus()
    if bus is None:
        raise HTTPException(503, "Nothing was sent: the Hub is not connected to the bus. "
                                 "Use the remote to stop the car if it is moving.")
    request_id = message.request_id
    waiter = roam_panel_cache.expect(request_id)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + STOP_WAIT_S
    sent, last_error = 0, ""
    try:
        while True:
            fresh = message.model_copy(update={"requested_at": _utcnow()})
            try:
                await asyncio.wait_for(
                    bus.publish(OPERATOR_REQUEST_CHANNEL,
                                BaseEnvelope(kind=PHYSICAL_BODY_OPERATOR_REQUEST_KIND, source=_source_ref(),
                                             correlation_id=request_id, payload=fresh.model_dump(mode="json"))),
                    timeout=max(STOP_RESEND_S, 0.05))
                sent += 1
                roam_panel_cache.stop_sent(request_id)
                if on_sent is not None:
                    on_sent(sent)
            except Exception as exc:  # noqa: BLE001 - try again until the deadline
                last_error = type(exc).__name__
                logger.warning("embodiment_stop_publish_failed request_id=%s error=%s", request_id, last_error)
            left = deadline - loop.time()
            done, _ = await asyncio.wait({waiter}, timeout=max(0.0, min(STOP_RESEND_S, left)))
            if done:
                return waiter.result()
            if loop.time() >= deadline:
                break
        if not sent:
            raise HTTPException(503, f"STOP may not have been sent ({last_error}). "
                                     "Use the remote to stop the car if it is moving.")
        return None
    finally:
        roam_panel_cache.forget(request_id)


def _begin_row(request: Request, route: str, message: BaseModel, *, request_id: str, op: str) -> Dict[str, Any]:
    asked = message.model_dump(mode="json", exclude_none=True)
    for known in ("request_id", "op", "who", "requested_at"):
        asked.pop(known, None)
    return request_log.begin(request_id=request_id, route=route, op=op, who="juniper",
                             caller_addr=getattr(request.client, "host", None), detail=asked)


def _finish_row(row: Dict[str, Any], answer: Any, *, ok: Optional[bool], reason: Optional[str]) -> None:
    if row["op"] != "stop" or row["route"] != "operator":
        row["sends"] = 1
    request_log.finish(row, state="no_answer" if answer is None else "answered", ok=ok, reason=reason)


def _operator_wait_s(body: OperatorBody) -> float:
    extra = 0.0
    if body.op == "jog" and body.duration_ms:
        extra = body.duration_ms / 1000.0
    elif body.op == "talk" and body.talk_seconds:
        extra = float(body.talk_seconds)
    return min(REPLY_WAIT_MAX_S, REPLY_WAIT_S + extra)


@router.post("/operator")
async def embodiment_operator(body: OperatorBody, request: Request,
                              x_requested_with: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _only_her_page(request, x_requested_with)
    request_id = str(uuid.uuid4())
    try:
        message = PhysicalBodyOperatorRequestV1(request_id=request_id, who="juniper",
                                                **body.model_dump(exclude_none=True))
    except ValidationError as exc:
        raise HTTPException(422, f"Nothing was sent: {_plain(exc)}") from exc
    global _stop_row
    if body.op == "stop":
        roam_panel_cache.stop_pressed(request_id)  # before anything that could fail
    row = _begin_row(request, "operator", message, request_id=request_id, op=body.op)

    def count(sent: int) -> None:
        row["sends"] = sent
        if sent == 1:
            request_log.save(row)

    try:
        if body.op == "stop":
            _stop_row = row
            wait_s = STOP_WAIT_S
            reply = await _send_stop_until_answered(message, on_sent=count)
        else:
            wait_s = _operator_wait_s(body)
            reply = await _send_and_wait(OPERATOR_REQUEST_CHANNEL, PHYSICAL_BODY_OPERATOR_REQUEST_KIND, message,
                                         request_id=request_id, corr=request_id, wait_s=wait_s)
    except HTTPException as exc:
        request_log.finish(row, state="send_failed", reason=str(exc.detail))
        raise
    if body.op == "stop" and getattr(reply, "ok", False) and row["taken_at"] is None:
        row["taken_at"] = _utcnow()  # a second STOP was pressed meanwhile, so the live view no longer follows this one
    _finish_row(row, reply, ok=getattr(reply, "ok", None), reason=getattr(reply, "reason", None))
    logger.info("embodiment_operator op=%s request_id=%s answered=%s ok=%s reason=%s", body.op, request_id,
                reply is not None, getattr(reply, "ok", None), getattr(reply, "reason", None))
    if reply is None:
        return {"sent": True, "answered": False, "op": body.op, "request_id": request_id, "waited_s": wait_s,
                "message": STOP_NO_ANSWER if body.op == "stop" else NO_ANSWER}
    return {"sent": True, "answered": True, "op": body.op, "request_id": request_id, "ok": reply.ok,
            "reason": reply.reason, "lease_id": reply.lease_id, "action_id": reply.action_id, "detail": reply.detail,
            "replied_at": reply.replied_at.isoformat()}


def _refuse(code: str, message: str) -> HTTPException:
    return HTTPException(409, {"code": code, "message": message, "sent": False})


@router.post("/roam")
async def embodiment_roam(body: RoamBody, request: Request,
                          x_requested_with: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _only_her_page(request, x_requested_with)
    now = _utcnow()
    car = physical_body_presence.snapshot(now=now)
    live = roam_panel_cache.snapshot(now=now)
    status = roam_panel_cache.status
    request_id, corr = str(uuid.uuid4()), str(uuid.uuid4())
    fields: Dict[str, Any] = {"op": body.op}
    if body.op == "start":
        lease_id = window_lease_id(car, live["roam"], now)
        if lease_id is None:
            raise _refuse("no_window", "Nothing was sent: no window is open. Open a window first.")
        end = await last_roam_end(now=now)
        if end["end"] and end["end"].get("reason") == ORION_STOPPED and not body.confirm_orion_stopped:
            raise _refuse("orion_stopped_last_roam",
                          "Orion stopped the last roam. Nothing was sent. Start again only if you mean to.")
        if end.get("could_not_read") and not body.confirm_orion_stopped:
            raise _refuse("last_roam_end_unreadable",
                          "The Hub could not read how the last roam ended, so it cannot tell whether Orion stopped it. "
                          "Nothing was sent. Start again only if you mean to.")
        if end.get("could_not_read"):
            logger.info("embodiment_roam_start_with_last_end_unreadable request_id=%s", request_id)
        if end["end"] and end["end"].get("reason") == ORION_STOPPED:
            logger.info("embodiment_roam_start_after_orion_stop request_id=%s last_roam=%s", request_id,
                        end["end"].get("roam_id"))
        fields.update(lease_id=lease_id, intent=(body.intent or "").strip() or "explore",
                      why=(body.why or "").strip() or "Juniper started it from the Hub panel",
                      max_seconds=body.max_seconds)
    else:
        running = status is not None and status.roam_id and status.phase not in ("idle", "ended")
        if not running:
            raise _refuse("no_roam", "Nothing was sent: the Hub knows of no running roam. STOP still works.")
        fields.update(roam_id=status.roam_id, intent=(body.intent or "").strip() or None, why=body.why)
    try:
        message = PhysicalBodyRoamRequestV1(request_id=request_id, correlation_id=corr, chooser="juniper",
                                            source_controller="orion-hub",
                                            **{k: v for k, v in fields.items() if v is not None})
    except ValidationError as exc:
        raise HTTPException(422, f"Nothing was sent: {_plain(exc)}") from exc
    row = _begin_row(request, "roam", message, request_id=request_id, op=body.op)
    try:
        answer = await _send_and_wait(ROAM_REQUEST_CHANNEL, PHYSICAL_BODY_ROAM_REQUEST_KIND, message,
                                      request_id=request_id, corr=corr, wait_s=REPLY_WAIT_S)
    except HTTPException as exc:
        request_log.finish(row, state="send_failed", reason=str(exc.detail))
        raise
    _finish_row(row, answer, ok=getattr(answer, "accepted", None), reason=getattr(answer, "refuse_reason", None))
    logger.info("embodiment_roam op=%s request_id=%s corr=%s answered=%s accepted=%s refuse=%s", body.op, request_id,
                corr, answer is not None, getattr(answer, "accepted", None), getattr(answer, "refuse_reason", None))
    if answer is None:
        return {"sent": True, "answered": False, "op": body.op, "request_id": request_id, "waited_s": REPLY_WAIT_S,
                "message": NO_ANSWER}
    return {"sent": True, "answered": True, "op": body.op, "request_id": request_id, "accepted": answer.accepted,
            "refuse_reason": answer.refuse_reason, "roam_id": answer.roam_id, "status": answer.model_dump(mode="json")}


__all__ = ["RoamPanelCache", "roam_panel_cache", "router"]


# --------------------------------------------------------------------------------------
# Who is at the car (car_door.py).
# --------------------------------------------------------------------------------------


def _not_the_car(request: Request) -> None:
    """The page has no login, so any browser in the house or on Tailscale counts as hers. The car's own computer never does: whoever is
    at the car would choose for themselves."""
    from scripts.settings import settings

    if car_host_allowed(getattr(request.client, "host", None), str(getattr(settings, "HUB_EXPLORE_TALK_CAR_IPS", "") or "")):
        raise HTTPException(403, "embodiment_panel_does_not_answer_the_car")


@router.get("/car-door")
async def embodiment_car_door(request: Request) -> Dict[str, Any]:
    # What people said at the car is on it, so Orion's sandbox does not get it.
    if is_docker_network_caller(getattr(request.client, "host", None)):
        raise HTTPException(403, "embodiment_panel_answers_only_the_hub_page")
    _not_the_car(request)
    return await car_door.state()


@router.post("/car-door")
async def embodiment_car_door_choose(body: CarDoorBody, request: Request,
                                     x_requested_with: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    _only_her_page(request, x_requested_with)
    _not_the_car(request)
    if not car_door.on():
        raise _refuse("off", "Nothing was changed: the switch for who is listening is off.")
    try:
        return await car_door.choose(drive_id=body.drive, who=body.who, name=body.name, keep=body.keep)
    except car_door.NoDrive as exc:
        raise _refuse("no_drive", "Nothing was changed: no drive is running, or its record cannot be read. "
                                  "Open a window first.") from exc
    except car_door.OtherDrive as exc:
        raise _refuse("other_drive", "Nothing was changed: another drive has started since. This page shows it now. Choose again.") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
