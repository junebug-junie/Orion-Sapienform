"""Periodic loop and HTTP routes for Hecate project sessions in ``orion-durable-runs``.

Owns ``orion_project_session`` writes, wake/ready tracking, heat & closet sampling,
150-minute step cutoff, 180-minute end time, closing lease check, and Juniper notifications.
All timers live in Postgres, so restarts never lose a session's end time or closing clock.
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional

from fastapi import APIRouter, HTTPException

from orion.projects.hecate_session import (
    HECATE_HOST,
    HECATE_LANE,
    SessionObservation,
    advance_session,
    budget_refusal,
    check_running_heat,
    check_start_heat,
    compute_weekly_budget,
    is_quiet_hours,
    load_config,
    plan_has_next_step,
    wake_failed_refusal,
)
from orion.rest_mode.state import QUIET_AFTER, host_of, status_of
from orion.rest_mode.store import RestReader
from orion.schemas.orion_project_session import (
    HecateSessionBudgetV1,
    HecateSessionConfigV1,
    OrionProjectSessionV1,
    ProjectSessionStartRequestV1,
    ProjectSessionStartResultV1,
)
from orion.schemas.rest_mode import RestModeStateV1

logger = logging.getLogger("orion-durable-runs.project_sessions")

EQUILIBRIUM_STATE_KEY = "equilibrium:state"


def _parse_iso(raw: Any) -> Optional[datetime]:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


async def read_hecate_heartbeat(redis: Any) -> Optional[datetime]:
    """Newest heartbeat timestamp for ``hecate`` from ``equilibrium:state``."""
    if redis is None:
        return None
    try:
        raw = await asyncio.wait_for(redis.hgetall(EQUILIBRIUM_STATE_KEY), timeout=2.0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("project_session_heartbeat_read_failed err=%s", type(exc).__name__)
        return None
    newest: Optional[datetime] = None
    for val in (raw or {}).values():
        try:
            text = val.decode("utf-8") if isinstance(val, (bytes, bytearray)) else str(val)
            entry = json.loads(text)
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(entry, Mapping):
            continue
        if host_of(entry.get("node")) != HECATE_HOST:
            continue
        ts = _parse_iso(
            entry.get("last_seen_ts")
            or entry.get("last_seen")
            or entry.get("timestamp")
            or entry.get("ts")
        )
        if ts is not None and (newest is None or ts > newest):
            newest = ts
    return newest


def read_plan_text(workdir: Optional[str]) -> Optional[str]:
    if not workdir:
        return None
    p = Path(workdir) / "PLAN.md"
    try:
        return p.read_text(encoding="utf-8") if p.is_file() else None
    except OSError:
        return None


class ProjectSessionLoop:
    """Drives active ``orion_project_session`` rows on a fixed cadence."""

    def __init__(
        self,
        *,
        store: Any,
        redis_of: Callable[[], Any],
        pool_state_fetcher: Callable[[], Awaitable[Optional[Mapping[str, Any]]]],
        model_prober: Optional[Callable[[], Awaitable[bool]]] = None,
        step_dispatcher: Optional[Callable[[OrionProjectSessionV1], Awaitable[Optional[str]]]] = None,
        run_status_reader: Optional[Callable[[str], Awaitable[Optional[str]]]] = None,
        rest_marker: Optional[Callable[[bool], Awaitable[None]]] = None,
        shutdown_fn: Optional[Callable[[OrionProjectSessionV1], Awaitable[None]]] = None,
        notifier: Optional[Callable[[str, str], Awaitable[bool]]] = None,
        clock: Callable[[], datetime] | None = None,
        cfg: Optional[HecateSessionConfigV1] = None,
        tick_sec: float = 30.0,
    ) -> None:
        self._store = store
        self._redis_of = redis_of
        self._pool_state_fetcher = pool_state_fetcher
        self._model_prober = model_prober
        self._step_dispatcher = step_dispatcher
        self._run_status_reader = run_status_reader
        self._rest_marker = rest_marker
        self._shutdown_fn = shutdown_fn
        self._notifier = notifier
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._cfg = cfg or load_config()
        self._tick_sec = tick_sec
        self._rest_reader = RestReader()
        self._start_lock = asyncio.Lock()
        self._last_tick_at: Optional[datetime] = None
        self._last_active_count: int = 0
        self._last_error: Optional[str] = None

    def health(self) -> dict[str, Any]:
        return {
            "last_tick_at": self._last_tick_at.isoformat() if self._last_tick_at else None,
            "active_sessions": self._last_active_count,
            "last_error": self._last_error,
            "limits": {
                "max_sessions_per_window": self._cfg.max_sessions_per_window,
                "window_days": self._cfg.window_days,
                "max_session_minutes": self._cfg.max_session_minutes,
                "step_cutoff_minutes": self._cfg.step_cutoff_minutes,
            },
        }

    async def budget(self) -> HecateSessionBudgetV1:
        now = self._clock()
        since = now - timedelta(days=self._cfg.window_days)
        recent = await self._store.list_recent(since=since)
        return compute_weekly_budget(recent, now=now, cfg=self._cfg)

    def _step_cutoff(self, session: OrionProjectSessionV1) -> Optional[datetime]:
        if session.woke_at is None:
            return None
        return session.woke_at + timedelta(minutes=self._cfg.step_cutoff_minutes)

    async def _safe_notify(self, title: str, body: str) -> bool:
        if self._notifier is None:
            return False
        try:
            return bool(await self._notifier(title, body))
        except Exception as exc:  # noqa: BLE001 -- notification failure must never abort session state
            logger.warning("project_session_notify_failed title=%s err=%s", title, type(exc).__name__)
            return False

    async def attach_run(self, session_id: str, run_id: str) -> Optional[OrionProjectSessionV1]:
        """Record ``active_run_id`` only after Hub confirmed durable-runs accepted the step."""
        async with self._start_lock:
            row = await self._store.get(session_id)
            if row is None or row.state == "ended":
                return None
            updated = row.model_copy(update={"active_run_id": run_id, "updated_at": self._clock()})
            await self._store.save(updated)
            return updated

    async def report_plan_status(self, project_id: str, *, has_next_step: bool) -> Optional[OrionProjectSessionV1]:
        """Hub reports whether ``PLAN.md`` still names a next step after closing a step.

        Hub already mounts ``/mnt/orion-fcc:ro``; durable-runs never needs a host bind mount
        just to inspect ``PLAN.md``. When ``has_next_step`` is False on an idle running session,
        move it directly to ``closing`` (``end_reason='no_next_step'``) and persist in Postgres.
        """
        async with self._start_lock:
            active_all = await self._store.list_active()
            row = next((s for s in active_all if s.project_id == project_id), None)
            if row is None or row.state != "running":
                return row
            if has_next_step:
                return row
            step_running, row = await self._active_step_running(row)
            if step_running:
                await self._store.save(row)
                return row
            now = self._clock()
            updated = row.model_copy(
                update={
                    "state": "closing",
                    "closing_at": now,
                    "end_reason": "no_next_step",
                    "updated_at": now,
                }
            )
            await self._store.save(updated)
            return updated

    async def start_session(self, req: ProjectSessionStartRequestV1) -> ProjectSessionStartResultV1:
        """Check weekly budget + strict cabinet heat, then reuse or open an ``orion_project_session``."""
        async with self._start_lock:
            return await self._start_session_locked(req)

    async def _start_session_locked(self, req: ProjectSessionStartRequestV1) -> ProjectSessionStartResultV1:
        now = self._clock()
        try:
            active_all = await self._store.list_active()
            since = now - timedelta(days=self._cfg.window_days)
            recent = await self._store.list_recent(since=since)
            budget = compute_weekly_budget(recent, now=now, cfg=self._cfg)
        except Exception as exc:  # noqa: BLE001
            return ProjectSessionStartResultV1(
                ok=False, status="unavailable", detail=f"store: {type(exc).__name__}: {exc}"
            )

        existing = next((s for s in active_all if s.project_id == req.project_id), None)
        if existing is not None:
            if existing.state == "closing":
                return ProjectSessionStartResultV1(
                    ok=False,
                    status="refused",
                    session_id=existing.session_id,
                    state=existing.state,
                    detail=f"hecate session {existing.session_id} is closing; no new steps",
                    budget=budget,
                )
            if existing.state == "running":
                _, cab_temp, cab_age = await self._store.read_cabinet_heat(
                    now=now, max_age_sec=self._cfg.max_reading_age_sec
                )
                heat = check_running_heat(
                    temp_c=cab_temp,
                    age_sec=cab_age,
                    stale_since=existing.heat_stale_since,
                    now=now,
                    cfg=self._cfg,
                )
                if heat.must_end:
                    reason = heat.verdict.reason if heat.verdict else (heat.end_reason or "thermal_gate")
                    return ProjectSessionStartResultV1(
                        ok=False,
                        status="refused",
                        session_id=existing.session_id,
                        state=existing.state,
                        detail=f"hecate session {existing.session_id} stopped by thermal gate: {reason}",
                        budget=budget,
                    )
                if not heat.allow_new_step:
                    reason = heat.verdict.reason if heat.verdict else "cabinet_heat_stale"
                    return ProjectSessionStartResultV1(
                        ok=False,
                        status="unavailable",
                        session_id=existing.session_id,
                        state=existing.state,
                        detail=f"hecate session {existing.session_id} paused for cabinet heat: {reason}",
                        budget=budget,
                    )
            if req.run_id and not existing.active_run_id:
                existing = existing.model_copy(update={"active_run_id": req.run_id, "updated_at": now})
                await self._store.save(existing)
            return ProjectSessionStartResultV1(
                ok=True,
                status="reused",
                session_id=existing.session_id,
                state=existing.state,
                step_cutoff_at=self._step_cutoff(existing),
                budget=budget,
            )

        other_active = next((s for s in active_all if s.project_id != req.project_id), None)
        if other_active is not None:
            return ProjectSessionStartResultV1(
                ok=False,
                status="refused",
                detail=(
                    f"hecate session refused: project {other_active.project_id} already holds "
                    f"active session {other_active.session_id} (state={other_active.state})"
                ),
                budget=budget,
            )

        refusal = budget_refusal(budget, self._cfg)
        if refusal is not None:
            return ProjectSessionStartResultV1(
                ok=False, status="refused", detail=refusal, budget=budget
            )

        wake_refusal = wake_failed_refusal(recent, concern_id=req.concern_id, now=now, cfg=self._cfg)
        if wake_refusal is not None:
            return ProjectSessionStartResultV1(
                ok=False, status="refused", detail=wake_refusal, budget=budget
            )

        if is_quiet_hours(now, self._cfg):
            return ProjectSessionStartResultV1(
                ok=False,
                status="unavailable",
                detail=(
                    f"hecate session deferred during quiet hours "
                    f"({self._cfg.quiet_hours_start:02d}:00-{self._cfg.quiet_hours_end:02d}:00 "
                    f"{self._cfg.quiet_hours_tz}); not paging Juniper"
                ),
                budget=budget,
            )

        deferred = await self._debug_lane_deferral(now)
        if deferred is not None:
            return ProjectSessionStartResultV1(ok=False, status="unavailable", detail=deferred, budget=budget)

        prev_state, temp_c, age_sec = await self._store.read_cabinet_heat(
            now=now, max_age_sec=self._cfg.max_reading_age_sec
        )
        heat_ok, heat_verdict = check_start_heat(
            temp_c=temp_c,
            age_sec=age_sec,
            previous_state=prev_state,
            now=now,
            cfg=self._cfg,
        )
        if not heat_ok:
            if heat_verdict.degraded:
                # Missing/stale/unknown-age sensor blink: start no session, return retryable unavailable
                # so Prime retries on its 60 s cadence instead of permanently closing the intention.
                return ProjectSessionStartResultV1(
                    ok=False,
                    status="unavailable",
                    detail=f"hecate session unavailable (thermal gate): {heat_verdict.reason}",
                    budget=budget,
                )
            # Genuinely hot (>= 32 C or waiting to cool <= 30.5 C): record the refusal on a non-counted ended row.
            refused_row = OrionProjectSessionV1(
                project_id=req.project_id,
                concern_id=req.concern_id,
                correlation_id=req.correlation_id,
                state="ended",
                asked_at=now,
                ended_at=now,
                heat_verdict=heat_verdict.model_dump(mode="json"),
                end_reason="refused",
                updated_at=now,
            )
            try:
                await self._store.insert(refused_row)
            except Exception as exc:  # noqa: BLE001 -- refusal still stands
                logger.warning("project_session_refusal_record_failed err=%s", type(exc).__name__)
            return ProjectSessionStartResultV1(
                ok=False,
                status="refused",
                session_id=refused_row.session_id,
                state="ended",
                detail=f"hecate session refused by thermal gate: {heat_verdict.reason}",
                budget=budget,
            )

        session = OrionProjectSessionV1(
            project_id=req.project_id,
            concern_id=req.concern_id,
            correlation_id=req.correlation_id,
            state="asked",
            asked_at=now,
            active_run_id=req.run_id,
            updated_at=now,
        )
        await self._store.insert(session)
        sent = await self._safe_notify(
            f"Hecate session requested ({session.session_id})",
            f"Project {req.project_id} opened a hecate session (part 3: Juniper powers hecate on/off). "
            f"Weekly allowance remaining before this session: "
            f"{budget.sessions_left}/{budget.sessions_max} sessions.",
        )
        session = session.model_copy(
            update={
                "notified_juniper_at": now if sent else None,
                "leases_seen": {
                    **(session.leases_seen or {}),
                    "start_notify": {"ok": sent, "at": now.isoformat()},
                },
                "updated_at": now,
            }
        )
        await self._store.save(session)
        return ProjectSessionStartResultV1(
            ok=True,
            status="opened",
            session_id=session.session_id,
            state=session.state,
            step_cutoff_at=None,
            budget=budget,
        )

    async def _debug_lane_deferral(self, now: datetime) -> Optional[str]:
        """Why a new session waits for a test on hecate's lane (orion/gpu_pool/debug_lane.py), or None.

        Not a failed wake: that would tell Juniper the machine did not answer, and close the concern for good. Prime asks
        again later. Once the test has ended and hecate is off, the session goes ahead: its request is what asks Juniper
        to power hecate on, and only then can the normal model come back.
        """
        pool_state = await self._pool_state_fetcher()
        if pool_state is None:
            return "hecate session deferred: the GPU pool did not answer, so nothing says whether a test has the lane"
        lane = ((pool_state.get("shed") or {}).get("debug_sessions") or {}).get(HECATE_LANE)
        if not lane:
            return None
        test = f"a test by {lane.get('actor')} ({lane.get('purpose')})"
        if lane.get("state") == "open":
            return f"hecate session deferred: {HECATE_LANE} is out of use for {test} until {lane.get('expires_at')} at the latest"
        heartbeat = await read_hecate_heartbeat(self._redis_of())
        if heartbeat is not None and now - heartbeat < QUIET_AFTER:
            return f"hecate session deferred: {test} on {HECATE_LANE} has ended, and its normal model is not back yet"
        return None

    async def _probe_model(self) -> bool:
        if self._model_prober is None:
            return False
        try:
            return bool(await self._model_prober())
        except Exception as exc:  # noqa: BLE001
            logger.warning("project_session_model_probe_failed err=%s", type(exc).__name__)
            return False

    async def _active_step_running(self, session: OrionProjectSessionV1) -> tuple[bool, OrionProjectSessionV1]:
        if not session.active_run_id or self._run_status_reader is None:
            return False, session
        try:
            info = await self._run_status_reader(session.active_run_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("project_session_run_status_failed run=%s err=%s", session.active_run_id, type(exc).__name__)
            return True, session
        if isinstance(info, Mapping):
            status = str(info.get("status") or "")
            lease_id = str(info.get("lease_id") or "").strip()
        else:
            status = str(info or "")
            lease_id = ""
        if lease_id and lease_id not in session.active_lease_ids:
            session = session.model_copy(update={"active_lease_ids": [*session.active_lease_ids, lease_id]})
        if status in ("completed", "failed", "cancelled", "abandoned"):
            inc = 1 if status == "completed" else 0
            return False, session.model_copy(
                update={"active_run_id": None, "steps_run": session.steps_run + inc}
            )
        if not status:
            # Unknown / never-submitted run id: clear phantom active_run_id instead of sticking forever.
            return False, session.model_copy(update={"active_run_id": None})
        return True, session

    async def tick_once(self) -> int:
        """Advance every non-ended session once. Returns number of active sessions inspected."""
        now = self._clock()
        self._last_tick_at = now
        try:
            active = await self._store.list_active()
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("project_session_list_active_failed err=%s", self._last_error)
            return 0
        self._last_active_count = len(active)
        self._last_error = None
        if not active:
            return 0

        await self._rest_reader.refresh(self._redis_of)
        rest_state: Optional[RestModeStateV1] = self._rest_reader.state
        hecate_hb = await read_hecate_heartbeat(self._redis_of())
        _, cab_temp, cab_age = await self._store.read_cabinet_heat(
            now=now, max_age_sec=self._cfg.max_reading_age_sec
        )
        closet_temp = await self._store.read_closet_temp(
            now=now, max_age_sec=self._cfg.max_reading_age_sec
        )
        pool_state = await self._pool_state_fetcher()
        hecate_resting = status_of(rest_state, HECATE_HOST) == "resting"

        for session in active:
            try:
                proj_status, workdir = await self._store.read_project_info(session.project_id)
                has_next = plan_has_next_step(read_plan_text(workdir))
                hb_recent = hecate_hb is not None and (
                    hecate_hb >= session.asked_at or (now - hecate_hb) < QUIET_AFTER
                )
                model_ready = False
                if session.state == "waking" or (session.state == "asked" and hb_recent):
                    model_ready = await self._probe_model()

                # Serialize read-modify-write against concurrent start_session / attach_run calls.
                async with self._start_lock:
                    fresh = await self._store.get(session.session_id)
                    if fresh is None or fresh.state == "ended":
                        continue
                    step_running, fresh = await self._active_step_running(fresh)
                    obs = SessionObservation(
                        hecate_heartbeat_at=hecate_hb,
                        model_ready=model_ready,
                        cabinet_temp_c=cab_temp,
                        cabinet_age_sec=cab_age,
                        closet_temp_c=closet_temp,
                        rest_state=rest_state,
                        pool_state=pool_state,
                        hecate_marked_resting=hecate_resting,
                        active_step_running=step_running,
                        project_status=proj_status,
                        plan_has_next_step=has_next,
                    )
                    updated, actions = advance_session(fresh, obs, now=now, cfg=self._cfg)
                    await self._store.save(updated)

                post_updates: dict[str, Any] = {}
                end_notify_record: Optional[dict[str, Any]] = None
                for action in actions:
                    if action.kind == "dispatch_step" and self._step_dispatcher is not None:
                        run_id = await self._step_dispatcher(updated)
                        if run_id:
                            post_updates["active_run_id"] = run_id
                    elif action.kind == "mark_resting" and self._rest_marker is not None:
                        await self._rest_marker(True)
                    elif action.kind == "clear_resting" and self._rest_marker is not None:
                        await self._rest_marker(False)
                    elif action.kind == "shutdown_hecate" and self._shutdown_fn is not None:
                        await self._shutdown_fn(updated)
                    elif action.kind == "notify_juniper":
                        sent = await self._safe_notify(
                            f"Hecate session {updated.session_id} ({updated.state})",
                            action.detail,
                        )
                        end_notify_record = {"ok": sent, "at": now.isoformat()}
                        if sent:
                            post_updates["notified_juniper_at"] = now

                if post_updates or end_notify_record is not None:
                    async with self._start_lock:
                        latest = await self._store.get(updated.session_id)
                        if latest is not None:
                            if end_notify_record is not None:
                                post_updates["leases_seen"] = {
                                    **(latest.leases_seen or {}),
                                    "end_notify": end_notify_record,
                                }
                            await self._store.save(latest.model_copy(update=post_updates))
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("project_session_tick_failed session=%s err=%s", session.session_id, self._last_error)

        return len(active)

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await self.tick_once()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._tick_sec)
            except asyncio.TimeoutError:
                pass


def build_project_session_router(loop_provider: Callable[[], Optional[ProjectSessionLoop]]) -> APIRouter:
    router = APIRouter(prefix="/project-sessions", tags=["project-sessions"])

    @router.post("/start", response_model=ProjectSessionStartResultV1)
    async def start_project_session(req: ProjectSessionStartRequestV1) -> ProjectSessionStartResultV1:
        loop = loop_provider()
        if loop is None:
            return ProjectSessionStartResultV1(
                ok=False, status="unavailable", detail="project_sessions_not_started"
            )
        return await loop.start_session(req)

    @router.get("/budget", response_model=HecateSessionBudgetV1)
    async def get_project_session_budget() -> HecateSessionBudgetV1:
        loop = loop_provider()
        if loop is None:
            raise HTTPException(status_code=503, detail="project_sessions_not_started")
        return await loop.budget()

    @router.get("", response_model=list[OrionProjectSessionV1])
    async def list_project_sessions(days: int = 7) -> list[OrionProjectSessionV1]:
        loop = loop_provider()
        if loop is None:
            raise HTTPException(status_code=503, detail="project_sessions_not_started")
        since = loop._clock() - timedelta(days=max(1, min(days, 90)))
        return await loop._store.list_recent(since=since)

    @router.post("/project/{project_id}/plan-status")
    async def report_project_plan_status(project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        loop = loop_provider()
        if loop is None:
            raise HTTPException(status_code=503, detail="project_sessions_not_started")
        if "plan_has_next_step" not in (body or {}):
            raise HTTPException(status_code=422, detail="plan_has_next_step is required")
        row = await loop.report_plan_status(project_id, has_next_step=bool(body["plan_has_next_step"]))
        return {
            "ok": True,
            "session_id": row.session_id if row is not None else None,
            "state": row.state if row is not None else None,
            "end_reason": row.end_reason if row is not None else None,
        }

    @router.post("/{session_id}/attach-run", response_model=OrionProjectSessionV1)
    async def attach_project_session_run(session_id: str, body: dict[str, Any]) -> OrionProjectSessionV1:
        loop = loop_provider()
        if loop is None:
            raise HTTPException(status_code=503, detail="project_sessions_not_started")
        run_id = str((body or {}).get("run_id") or "").strip()
        if not run_id:
            raise HTTPException(status_code=422, detail="run_id is required")
        row = await loop.attach_run(session_id, run_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"active session {session_id} not found")
        return row

    @router.get("/{session_id}", response_model=OrionProjectSessionV1)
    async def get_project_session(session_id: str) -> OrionProjectSessionV1:
        loop = loop_provider()
        if loop is None:
            raise HTTPException(status_code=503, detail="project_sessions_not_started")
        row = await loop._store.get(session_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"session {session_id} not found")
        return row

    return router
