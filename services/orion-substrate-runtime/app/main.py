from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query

from orion.core.bus.resilience import subscription_health

from .cursor_reset import (
    parse_timestamp_at,
    record_cursor_reset,
    require_operator_token,
    validate_cursor_name,
    validate_mode,
)
from .grammar_truth import build_substrate_grammar_truth
from .quarantine_ack import (
    record_quarantine_ack,
    reducer_key_for_cursor,
    validate_cursor_name as validate_quarantine_cursor_name,
    require_operator_token as require_quarantine_operator_token,
)
from .finalize_appraisal_listener import (
    start_finalize_appraisal_listener,
    stop_finalize_appraisal_listener,
)
from .post_turn_closure_listener import (
    start_post_turn_closure_listener,
    stop_post_turn_closure_listener,
)
from .goal_context_listener import (
    start_goal_context_listener,
    stop_goal_context_listener,
)
from .ask_answered_listener import (
    start_ask_answered_listener,
    stop_ask_answered_listener,
)
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly
from orion.substrate.execution_loop.constants import EXECUTION_TRAJECTORY_PROJECTION_ID
from orion.substrate.chat_loop.constants import CHAT_SESSION_PROJECTION_ID
from orion.substrate.route_loop.constants import ROUTE_ARBITRATION_PROJECTION_ID

from .settings import get_settings
from .store import GRAMMAR_CURSOR_REGISTRY
from .worker import BiometricsSubstrateWorker

_settings = get_settings()
logging.basicConfig(level=getattr(logging, _settings.log_level.upper(), logging.INFO))

logger = logging.getLogger("orion.substrate.runtime.main")

worker = BiometricsSubstrateWorker()
_finalize_listener_task = None
_closure_listener_task = None
_goal_context_listener_task = None
_ask_answered_listener_task = None
_walkway_seen_task = None
_person_graph_task = None
heartbeat_chassis: HeartbeatOnly | None = None


def build_heartbeat_chassis() -> HeartbeatOnly:
    """Own, independent bus connection publishing SystemHealthV1 to orion:system:health
    every heartbeat_interval_sec. Deliberately separate from `worker.bus` (the worker's
    own reducer/listener bus connection) so this pilot-5 rollout (see
    docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md) cannot
    interfere with the worker's existing task list/lifecycle."""
    s = get_settings()
    return HeartbeatOnly(
        ChassisConfig(
            service_name=s.service_name,
            service_version=s.service_version,
            node_name=s.node_name,
            bus_url=s.orion_bus_url,
            bus_enabled=s.orion_bus_enabled,
            heartbeat_interval_sec=s.heartbeat_interval_sec,
        )
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _finalize_listener_task, _closure_listener_task, _goal_context_listener_task, _ask_answered_listener_task, heartbeat_chassis
    global _walkway_seen_task, _person_graph_task
    # Advertise that this process reads the assertion-core graph shapes, so the referent/
    # assertion projectors' readiness gate can open. Background thread; never blocks or raises.
    from orion.substrate.reader_capability import advertise_at_startup

    advertise_at_startup()
    await worker.start()
    if worker.bus is not None:
        _finalize_listener_task = await start_finalize_appraisal_listener(
            worker.bus,
            worker.stop_event,
        )
        _closure_listener_task = await start_post_turn_closure_listener(
            worker.bus,
            worker.stop_event,
            on_closure=worker.handle_post_turn_closure,
        )
        _goal_context_listener_task = await start_goal_context_listener(
            worker.bus,
            worker.stop_event,
        )
        _ask_answered_listener_task = await start_ask_answered_listener(
            worker.bus,
            worker.stop_event,
            get_store=lambda: worker._get_substrate_graph_store(log_label="ask_answered_store_init_failed"),
            get_engine=worker._get_sql_engine,
        )
    # Walkway rollups -> "seen on <day>" links for named people (app/walkway_seen_loop.py).
    # Clocked, no bus: runs whether or not the bus is up.
    from .walkway_seen_loop import run_walkway_seen_loop

    _walkway_seen_task = asyncio.create_task(
        run_walkway_seen_loop(
            get_store=lambda: worker._get_substrate_graph_store(log_label="walkway_seen_store_init_failed"),
            get_engine=worker._get_sql_engine,
            settings=get_settings(),
            stop_event=worker.stop_event,
        ),
        name="substrate-walkway-seen",
    )
    # person / person_link rows -> person nodes + instance_of claims (app/person_graph_loop.py).
    from .person_graph_loop import run_person_graph_loop

    _person_graph_task = asyncio.create_task(
        run_person_graph_loop(
            get_store=lambda: worker._get_substrate_graph_store(log_label="person_graph_store_init_failed"),
            settings=get_settings(),
            stop_event=worker.stop_event,
        ),
        name="substrate-person-graph",
    )
    try:
        heartbeat_chassis = build_heartbeat_chassis()
        await heartbeat_chassis.start_background()
        logger.info(
            "system_health_heartbeat_started service=%s interval_sec=%s",
            _settings.service_name,
            _settings.heartbeat_interval_sec,
        )
    except Exception as exc:
        logger.warning("system_health_heartbeat_start_failed error=%s", exc)
        heartbeat_chassis = None
    try:
        yield
    finally:
        if heartbeat_chassis is not None:
            try:
                await heartbeat_chassis.stop()
            except Exception as exc:
                logger.warning("system_health_heartbeat_stop_error error=%s", exc)
            heartbeat_chassis = None
        await stop_finalize_appraisal_listener(_finalize_listener_task)
        _finalize_listener_task = None
        await stop_post_turn_closure_listener(_closure_listener_task)
        _closure_listener_task = None
        await stop_goal_context_listener(_goal_context_listener_task)
        _goal_context_listener_task = None
        await stop_ask_answered_listener(_ask_answered_listener_task)
        _ask_answered_listener_task = None
        if _walkway_seen_task is not None and not _walkway_seen_task.done():
            _walkway_seen_task.cancel()
            await asyncio.gather(_walkway_seen_task, return_exceptions=True)
        _walkway_seen_task = None
        if _person_graph_task is not None and not _person_graph_task.done():
            _person_graph_task.cancel()
            await asyncio.gather(_person_graph_task, return_exceptions=True)
        _person_graph_task = None
        await worker.stop()


app = FastAPI(title="orion-substrate-runtime", lifespan=lifespan)


def _street_attention_status() -> dict | None:
    try:
        return worker.street_attention_status()
    except Exception:  # noqa: BLE001 -- counters must never cost /health
        logger.warning("street_attention_status_failed", exc_info=True)
        return None


def _room_attention_status() -> dict | None:
    try:
        return worker.room_attention_status()
    except Exception:  # noqa: BLE001 -- counters must never cost /health
        logger.warning("room_attention_status_failed", exc_info=True)
        return None


def _prediction_surprise_status() -> dict | None:
    try:
        return worker.prediction_surprise_status()
    except Exception:  # noqa: BLE001 -- counters must never cost /health
        logger.warning("prediction_surprise_status_failed", exc_info=True)
        return None


def _prediction_turn_surprise_status() -> dict | None:
    try:
        return worker.prediction_turn_surprise_status()
    except Exception:  # noqa: BLE001 -- counters must never cost /health
        logger.warning("prediction_turn_surprise_status_failed", exc_info=True)
        return None


def _prediction_joint_surprise_status() -> dict | None:
    try:
        return worker.prediction_joint_surprise_status()
    except Exception:  # noqa: BLE001 -- counters must never cost /health
        logger.warning("prediction_joint_surprise_status_failed", exc_info=True)
        return None


def _prediction_street_rhythm_status() -> dict | None:
    try:
        return worker.prediction_street_rhythm_status()
    except Exception:  # noqa: BLE001 -- counters must never cost /health
        logger.warning("prediction_street_rhythm_status_failed", exc_info=True)
        return None


@app.get("/health")
async def health() -> dict:
    s = get_settings()
    snap = build_substrate_grammar_truth(worker._store)
    # A dead bus listener left this process up and "healthy" while chat lost
    # finalize appraisal (2026-10-20), so listener state counts toward ok.
    listeners = subscription_health()
    # The attention contest and dynamics loops stopped for 41 h while this said ok (issue #5004).
    graph_loops = worker.graph_loop_status()
    graph_loops_ok = not any(loop["stalled"] for loop in graph_loops.values())
    ok = bool(snap["ok"]) and listeners["ok"] and graph_loops_ok
    return {
        "status": "ok" if ok else "degraded",
        "ok": ok,
        "degraded": bool(snap["degraded"]) or not listeners["ok"] or not graph_loops_ok,
        "grammar_ok": snap["ok"],
        "listeners_ok": listeners["ok"],
        "listeners_down": listeners["down"],
        "listeners": listeners["listeners"],
        "graph_loops_ok": graph_loops_ok,
        "graph_loops": graph_loops,
        # node:substrate.street gate counters (orion/substrate/street_attention.py).
        "street_attention": _street_attention_status(),
        "room_attention": _room_attention_status(),
        # node:prediction.room / .body windows (orion/substrate/prediction_surprise.py).
        "prediction_surprise": _prediction_surprise_status(),
        # node:prediction.chat_turn window (orion/substrate/prediction_turn_surprise.py).
        "prediction_turn_surprise": _prediction_turn_surprise_status(),
        # node:prediction.body_joint / .room_joint windows (orion/substrate/prediction_joint_surprise.py).
        "prediction_joint_surprise": _prediction_joint_surprise_status(),
        # node:prediction.street_rhythm window + shadow state (orion/substrate/prediction_street_rhythm.py).
        "prediction_street_rhythm": _prediction_street_rhythm_status(),
        "service": s.service_name,
        "version": s.service_version,
        "node": s.node_name,
    }


@app.get("/grammar/truth")
async def grammar_truth() -> dict:
    return build_substrate_grammar_truth(worker._store)


@app.get("/projections/execution_trajectory")
async def execution_trajectory() -> dict:
    proj = worker._store.load_execution_trajectory(EXECUTION_TRAJECTORY_PROJECTION_ID)
    if proj is None:
        return {"ok": False, "reason": "no_projection"}
    return {"ok": True, "projection": proj.model_dump(mode="json")}


@app.get("/projections/chat_session")
async def chat_session() -> dict:
    proj = worker._store.load_chat_session_projection(CHAT_SESSION_PROJECTION_ID)
    if proj is None:
        return {"ok": False, "reason": "no_projection"}
    return {"ok": True, "projection": proj.model_dump(mode="json")}


@app.get("/projections/route_arbitration")
async def route_arbitration() -> dict:
    proj = worker._store.load_route_arbitration(ROUTE_ARBITRATION_PROJECTION_ID)
    if proj is None:
        return {"ok": False, "reason": "no_projection"}
    return {"ok": True, "projection": proj.model_dump(mode="json")}


@app.get("/projections/system_one_appraisal")
async def system_one_appraisal() -> dict:
    """Latest shadow System One appraisal. Read-only; no behavior is driven here."""
    proj = await asyncio.to_thread(worker._store.load_latest_system_one_appraisal)
    if proj is None:
        return {"ok": False, "reason": "no_projection"}
    return {"ok": True, "projection": proj.model_dump(mode="json")}


@app.post("/grammar/cursor/reset")
async def reset_grammar_cursor(
    cursor_name: str = Query(...),
    mode: str = Query(...),
    at: str | None = Query(None, description="Timezone-aware ISO timestamp for mode=timestamp"),
    actor: Annotated[str, Depends(require_operator_token)] = "",
) -> dict:
    """Internal operator endpoint. Not exposed via hub/Caddy. Requires X-Orion-Operator-Token."""
    try:
        valid_name = validate_cursor_name(cursor_name)
        valid_mode = validate_mode(mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    at_timestamp = None
    if valid_mode == "timestamp":
        if not at:
            raise HTTPException(status_code=400, detail="timestamp mode requires at parameter")
        try:
            at_timestamp = parse_timestamp_at(at)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        result = worker._store.reset_grammar_cursor(
            cursor_name=valid_name,
            mode=valid_mode,
            at_timestamp=at_timestamp,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    record_cursor_reset(
        cursor_name=valid_name,
        mode=valid_mode,
        requested_timestamp=at,
        prior_created_at=result.get("prior_created_at"),
        prior_event_id=result.get("prior_event_id"),
        new_created_at=result["new_created_at"],
        new_event_id=result["new_event_id"],
        actor=actor or "operator",
        history_may_be_skipped=bool(result.get("history_may_be_skipped")),
    )
    return result


@app.post("/grammar/quarantine/ack")
async def acknowledge_quarantine(
    cursor_name: str = Query(...),
    event_id: str | None = Query(None),
    ack_all: bool = Query(False, description="Acknowledge all unacked quarantine for cursor"),
    actor: Annotated[str, Depends(require_quarantine_operator_token)] = "",
) -> dict:
    """Internal operator endpoint. Acknowledges durable poison quarantine without erasing audit trail."""
    try:
        valid_name = validate_quarantine_cursor_name(cursor_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if ack_all and event_id:
        raise HTTPException(status_code=400, detail="ack_all cannot be combined with event_id")
    if not ack_all and not event_id:
        raise HTTPException(status_code=400, detail="event_id required unless ack_all=true")

    try:
        acknowledged_count = worker._store.acknowledge_quarantine(
            cursor_name=valid_name,
            event_id=event_id,
            ack_all=ack_all,
            actor=actor or "operator",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    record_quarantine_ack(
        cursor_name=valid_name,
        reducer_key=reducer_key_for_cursor(valid_name),
        event_id=event_id,
        ack_all=ack_all,
        actor=actor or "operator",
        acknowledged_count=acknowledged_count,
    )
    return {
        "cursor_name": valid_name,
        "event_id": event_id,
        "ack_all": ack_all,
        "acknowledged_count": acknowledged_count,
    }
