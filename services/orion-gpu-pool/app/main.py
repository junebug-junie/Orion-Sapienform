"""orion-gpu-pool: the one lease queue for every GPU on circe.

Bus first (spec, "Transport and telemetry"): leases, state and operator control are bus RPC;
HTTP is only /health and a read-only /v1/pool debug mirror. Only the Postgres advisory-lock
holder subscribes to anything, so a second replica can never double-grant.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly, Hunter, Rabbit
from orion.core.bus.rpc_health_publish import RpcHealthPublisher
from orion.core.bus.work_queue import RedisStreamWorkQueue
from redis import asyncio as aioredis
from orion.gpu_pool.value_order import ValueOrderConfig
from orion.gpu_pool.config import SWAP_GUARDS, PoolConfig, load_pool_config, ready_body_ok
from orion.gpu_pool.debug_lane import key_ready, parse_debug_lanes, read_key
from orion.gpu_pool.discovery import Probe, load_profiles
from orion.gpu_pool.lease_graph import build_lease_graph
from orion.schemas.gpu_pool import (
    GPU_LEASE_REPLY_KIND, GPU_POOL_ACTUATE_RESULT_CHANNEL, GPU_POOL_CONTROL_REPLY_KIND,
    GPU_POOL_CONTROL_REQUEST_CHANNEL, GPU_POOL_LEASE_REQUEST_CHANNEL, GPU_POOL_STATE_KIND,
    GPU_POOL_SHED_REQUEST_CHANNEL, GPU_POOL_SHED_RESULT_KIND, GPU_POOL_STATE_REQUEST_CHANNEL,
    LLM_WORKER_ANNOUNCE_CHANNEL, GpuActuateResultV1, GpuLeaseReplyV1, GpuLeaseRequestV1, GpuPoolControlReplyV1,
    GpuPoolControlV1, GpuPoolShedReasonRequestV1, GpuPoolShedResultV1, GpuPoolStateRequestV1,
    LlmWorkerAnnounceV1,
)
from orion.gpu_pool.orion_shed import OrionShedCaps

from orion.schemas.hardware_watch import (
    HARDWARE_WATCH_INCIDENT_CHANNEL, HARDWARE_WATCH_REFLEX_SHED_CHANNEL, HardwareWatchIncidentV1,
    HardwareWatchReflexShedV1,
)
from orion.gpu_pool.body_session import BODY_STATE_CHANNEL
from orion.schemas.physical_body import PhysicalBodyStateV1

from app.controller_alert import build_debug_request, build_fault_request, build_perception_request, make_notify_alert
from app.guards import GuardReader
from app.orion_shed_store import PostgresOrionShedLedger
from app.runtime import SLOW_LOCK_MS, PoolRuntime
from app.settings import get_settings
from app.store import CHECKPOINT_SCHEMA, PostgresStore, ensure_checkpoint_schema, pool_kwargs

_settings = get_settings()
logging.basicConfig(level=getattr(logging, _settings.log_level.upper(), logging.INFO))
logger = logging.getLogger("orion-gpu-pool.main")

runtime: PoolRuntime | None = None
_bus: OrionBusAsync | None = None
_tasks: list[asyncio.Task] = []
_chassis: list[Any] = []
_publisher: RpcHealthPublisher | None = None
_event_stream: RedisStreamWorkQueue | None = None
_pool: Any = None
_store: PostgresStore | None = None
_stop = asyncio.Event()


def _cfg() -> ChassisConfig:
    s = _settings
    return ChassisConfig(service_name=s.service_name, service_version=s.service_version, node_name=s.node_name,
                         bus_url=s.orion_bus_url, bus_enabled=s.orion_bus_enabled,
                         heartbeat_interval_sec=s.heartbeat_interval_sec)


def _source() -> ServiceRef:
    return ServiceRef(name=_settings.service_name, version=_settings.service_version, node=_settings.node_name)


def _reply(env: BaseEnvelope, kind: str, payload: Any) -> BaseEnvelope:
    return BaseEnvelope(kind=kind, source=_source(), correlation_id=env.correlation_id,
                        payload=payload.model_dump(mode="json"))


async def _probe(client: httpx.AsyncClient, role: str, url: str, kind: str, health: str, backend: str = "llamacpp",
                 strict: bool = False) -> Probe:
    """One look at a role's port. ``strict`` (a launch-managed service, RoleSpec.discovery_strict):
    ``health`` is the role's ``launch.ready`` path and the answer must be a 2xx whose JSON passes
    ``ready_body_ok`` -- the controller's own readiness contract. Otherwise a service is up when its
    ``health`` path answers below 500 (kev's /docs is HTML)."""
    now = datetime.now(timezone.utc)
    try:
        if kind == "llm" and backend == "vllm":
            health_response = await client.get(f"{url}/health")
            health_response.raise_for_status()
            models = await client.get(f"{url}/v1/models")
            models.raise_for_status()
            info = await client.get(f"{url}/orion/server-info")
            info.raise_for_status()
            return Probe(True, {"models": models.json(), "server_info": info.json()},
                         checked_at=now, backend="vllm")
        if kind == "llm":
            r = await client.get(f"{url}/props")
            r.raise_for_status()
            return Probe(True, r.json(), checked_at=now, backend=backend)
        r = await client.get(f"{url}{health}")
        if strict:
            body = r.json() if r.is_success else None
            if r.is_success and ready_body_ok(body):
                return Probe(True, checked_at=now)
            return Probe(False, error=f"not ready: HTTP {r.status_code} on {health}", checked_at=now)
        return Probe(r.status_code < 500, error=None if r.status_code < 500 else f"HTTP {r.status_code}",
                     checked_at=now)
    except Exception as exc:  # noqa: BLE001
        return Probe(False, error=f"{type(exc).__name__}: {exc}"[:300], checked_at=now)


def debug_lanes(text: str, cfg: PoolConfig) -> dict[str, int]:
    """GPU_POOL_DEBUG_LANES, or no lanes at all when it does not parse: a typo here must not stop the pool, which every
    model call needs. tests/test_debug_lane_runtime.py parses the value that ships."""
    try:
        return parse_debug_lanes(text, cfg)
    except ValueError as exc:
        logger.error("gpu_pool_debug_lanes_invalid value=%r err=%s -- no debug lane can open", text, exc)
        return {}


def make_prober(client: httpx.AsyncClient, cfg: PoolConfig, engine_of=lambda role: None):
    """The runtime's prober: each role's backend, and the strict ready contract for a
    launch-managed service (the runtime passes RoleSpec.discovery_path as ``health``). ``engine_of(role)`` names the
    engine there when it is not the role's own (PoolRuntime.engine)."""
    async def prober(role, url, kind, health):
        spec = cfg.roles[role]
        return await _probe(client, role, url, kind, health, engine_of(role) or spec.backend, strict=spec.discovery_strict)
    return prober


async def _on_lease(env: BaseEnvelope) -> BaseEnvelope | None:
    try:
        req = GpuLeaseRequestV1.model_validate(env.payload or {})
    except Exception as exc:  # noqa: BLE001
        return _reply(env, GPU_LEASE_REPLY_KIND, GpuLeaseReplyV1(status="unavailable", reason=f"invalid:{exc}"[:300]))
    return _reply(env, GPU_LEASE_REPLY_KIND, await dispatch_lease(runtime, req))


async def dispatch_lease(rt: Any, req: GpuLeaseRequestV1) -> GpuLeaseReplyV1:
    # Every verb is named explicitly: an unknown verb must never fall through to cancel (before
    # 4.1 it did, so a "status" read would have ended the very lease it asked about).
    if req.verb == "acquire":
        return await rt.acquire(req)
    if req.verb == "attach":
        return await rt.attach(req)
    if not req.lease_id:
        return GpuLeaseReplyV1(status="unknown_lease", reason="lease_id required")
    if req.verb == "status":
        return await rt.status(req.lease_id)
    if req.verb == "heartbeat":
        return await rt.heartbeat(req.lease_id)
    if req.verb == "release":
        return await rt.release(req.lease_id, req.outcome or "ok", req.detail)
    if req.verb == "cancel":
        return await rt.cancel(req.lease_id)
    return GpuLeaseReplyV1(status="unavailable", lease_id=req.lease_id, reason=f"unknown_verb:{req.verb}")


async def _on_state(env: BaseEnvelope) -> BaseEnvelope | None:
    req = GpuPoolStateRequestV1.model_validate(env.payload or {})
    return _reply(env, GPU_POOL_STATE_KIND, await runtime.snapshot(
        include_leases=req.include_leases, include_config=req.include_config, history_for=req.history_for))


async def _on_control(env: BaseEnvelope) -> BaseEnvelope | None:
    try:
        ctl = GpuPoolControlV1.model_validate(env.payload or {})
    except Exception as exc:  # noqa: BLE001
        return _reply(env, GPU_POOL_CONTROL_REPLY_KIND, GpuPoolControlReplyV1(ok=False, reason=f"invalid:{exc}"[:300]))
    out = await runtime.control(ctl)
    logger.info("gpu_pool_control verb=%s actor=%s ok=%s reason=%s", ctl.verb, ctl.actor, out.ok, out.reason)
    return _reply(env, GPU_POOL_CONTROL_REPLY_KIND, out)


async def _on_shed(env: BaseEnvelope) -> BaseEnvelope | None:
    """Orion's learned shed action (orion_self_shed only; the schema refuses cooling_incident)."""
    try:
        req = GpuPoolShedReasonRequestV1.model_validate(env.payload or {})
    except Exception as exc:  # noqa: BLE001
        return _reply(env, GPU_POOL_SHED_RESULT_KIND, GpuPoolShedResultV1(
            ok=False, state="refused", refusal=f"invalid:{exc}"[:300]))
    out = await runtime.orion_shed_request(req)
    logger.info("gpu_pool_orion_shed_rpc action=%s dispatch_id=%s state=%s refusal=%s shed_id=%s",
                req.action, req.dispatch_id, out.state, out.refusal, out.shed_id)
    return _reply(env, GPU_POOL_SHED_RESULT_KIND, out)


async def _on_actuate_result(env: BaseEnvelope) -> None:
    try:
        res = GpuActuateResultV1.model_validate(env.payload or {})
    except Exception as exc:  # noqa: BLE001
        logger.warning("gpu_pool_actuate_result_invalid err=%s", exc)
        return
    await runtime.on_actuate_result(res)


async def _guards_forever(reader: GuardReader) -> None:
    """Read the swap-load guards outside the runtime lock (HTTP must not stall lease RPCs) and
    hand the result over with one attribute assignment."""
    async with httpx.AsyncClient(timeout=3) as client:
        while not _stop.is_set():
            try:
                runtime.guard_states = await reader.read(client)
            except Exception as exc:  # noqa: BLE001 -- a guard that cannot be read blocks loads
                runtime.guard_states = {g: f"unavailable:{type(exc).__name__}" for g in SWAP_GUARDS}
                logger.warning("gpu_pool_guard_read_failed err=%s", exc)
            try:
                await asyncio.wait_for(_stop.wait(), timeout=_settings.guard_refresh_sec)
            except asyncio.TimeoutError:
                pass


async def _on_body_state(env: BaseEnvelope) -> None:
    """Body state -> yield long GPU jobs while the car session is live. Does not command the car."""
    try:
        state = PhysicalBodyStateV1.model_validate(env.payload or {})
    except Exception as exc:  # noqa: BLE001
        logger.warning("gpu_pool_body_state_invalid err=%s", str(exc)[:300])
        return
    runtime.note_body_state(state, runtime.now())


async def _on_incident(env: BaseEnvelope) -> None:
    """orion-hardware-watch incident -> the cooling_incident shed signal (U4)."""
    try:
        ev = HardwareWatchIncidentV1.model_validate(env.payload or {})
    except Exception as exc:  # noqa: BLE001
        logger.warning("gpu_pool_incident_invalid err=%s", str(exc)[:300])
        return
    did = await runtime.handle_incident(ev)
    if did != "ignored" and did != "noop":
        logger.info("gpu_pool_shed_signal %s incident=%s rule=%s transition=%s shed=%s", did, ev.incident_id,
                    ev.rule, ev.transition, ev.shed.reason if ev.shed else None)


async def _on_reflex_shed(env: BaseEnvelope) -> None:
    """orion-hardware-watch v2 reflex -> cabinet_hot / cabinet_unknown on the shed board (D2)."""
    try:
        sig = HardwareWatchReflexShedV1.model_validate(env.payload or {})
    except Exception as exc:  # noqa: BLE001
        logger.warning("gpu_pool_reflex_shed_invalid err=%s", str(exc)[:300])
        return
    did = await runtime.handle_reflex_shed(sig)
    if did not in ("refreshed", "noop"):
        logger.warning("gpu_pool_reflex_shed %s source=%s reason=%s active=%s temp_c=%s", did, sig.source_id,
                       sig.reason, sig.active, sig.cabinet.get("temp_c"))


async def _on_announce(env: BaseEnvelope) -> None:
    try:
        await runtime.on_announce(LlmWorkerAnnounceV1.model_validate(env.payload or {}))
    except Exception as exc:  # noqa: BLE001
        logger.warning("gpu_pool_announce_invalid err=%s", exc)


PRUNE_EVERY_SEC = 600.0


async def _prune_forever() -> None:
    """Bound the checkpoint tables: one lease per inference is tens of thousands of threads a
    day. Outside the runtime lock -- released threads are never resumed."""
    while not _stop.is_set():
        try:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=_settings.lease_retention_hours)
            forgotten = await _store.prune_checkpoints(cutoff)
            if forgotten:
                logger.info("gpu_pool_leases_pruned leases=%s older_than=%s", forgotten, cutoff.isoformat())
        except Exception:  # noqa: BLE001 -- retention must never take the pool down
            logger.exception("gpu_pool_checkpoint_prune_failed")
        try:
            await asyncio.wait_for(_stop.wait(), timeout=PRUNE_EVERY_SEC)
        except asyncio.TimeoutError:
            pass


async def _tick_forever() -> None:
    import os

    checked = 0.0
    while not _stop.is_set():
        now = asyncio.get_running_loop().time()
        if _store is not None and now - checked >= 10:
            checked = now
            if not await _store.leader_alive():
                # Another replica may now hold the lock; writing on would risk double grants.
                logger.critical("gpu_pool_leader_lock_lost -- exiting so the container restarts")
                os._exit(3)
        try:
            await runtime.tick()
        except Exception:  # noqa: BLE001 -- one bad tick must not stop the pool
            logger.exception("gpu_pool_tick_failed")
        try:
            await asyncio.wait_for(_stop.wait(), timeout=_settings.tick_sec)
        except asyncio.TimeoutError:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    global runtime, _bus, _publisher, _pool, _store, _event_stream
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg_pool import AsyncConnectionPool

    cfg = load_pool_config(_settings.config_path)
    profiles = load_profiles(_settings.profiles_path)
    logger.info("gpu_pool_config digest=%s cards=%s roles=%s mode=%s", cfg.digest, sorted(cfg.cards),
                sorted(cfg.roles), _settings.mode)

    heartbeat = HeartbeatOnly(_cfg())
    await heartbeat.start_background()
    _chassis.append(heartbeat)

    # One pool for the checkpointer and the projection (see feedback: the saver needs a pool).
    from orion.postgres.checkpoint_setup import refuse_unless_current
    from orion.postgres.dsn import require_nonempty, with_application_name

    dsn = with_application_name(
        require_nonempty(_settings.postgres_uri, "GPU_POOL_PG_DSN", "orion_gpu_pool"),
        "orion-gpu-pool",
    )
    await ensure_checkpoint_schema(dsn)
    _pool = AsyncConnectionPool(conninfo=dsn, min_size=2, max_size=10, open=False,
                                kwargs=pool_kwargs())
    await _pool.open()
    from orion.postgres.dsn import require_role

    async with _pool.connection() as conn:
        row = await (await conn.execute("SELECT current_user")).fetchone()
        require_role(row["current_user"], "orion_gpu_pool")
    saver = AsyncPostgresSaver(_pool)
    # No CREATE on gpu_pool. setup() fails on CREATE TABLE IF NOT EXISTS even when
    # the tables exist. Skip it when checkpoint_migrations is already current.
    await refuse_unless_current(_pool, "gpu_pool")
    _store = PostgresStore(_pool, conninfo=dsn)
    logger.info("gpu_pool_waiting_for_leader_lock")
    await _store.leader()
    logger.info("gpu_pool_leader_acquired")
    # Only now (single writer): add any missing additive projection columns. A lock it cannot get
    # in time leaves the pool SERVING degraded (see PostgresStore.heal_schema), never exiting --
    # the pool is the only path for every LLM call. Raises only for a missing table/non-additive
    # column (SchemaNotHealable): that one still needs the operator migration.
    schema = await _store.heal_schema()
    logger.info("gpu_pool_schema state=%s applied=%s missing=%s", schema["state"], schema["applied"],
                schema["missing"])
    moved = await _store.adopt_public_checkpoints()  # only now: the previous writer has exited
    if moved:
        logger.info("gpu_pool_checkpoints_adopted rows=%s schema=%s", moved, CHECKPOINT_SCHEMA)

    _bus = OrionBusAsync(url=_settings.orion_bus_url, enabled=_settings.orion_bus_enabled)
    await _bus.connect()
    _publisher = RpcHealthPublisher(
        enabled=_settings.rpc_health_publish_enabled, bus_getter=lambda: _bus, service=_settings.service_name,
        node=_settings.node_name, instance="main", source=_source(),
        interval_sec=_settings.rpc_health_publish_interval_sec, include_channel_latency=True)
    _publisher.start()

    client = httpx.AsyncClient(timeout=_settings.probe_timeout_sec)

    prober = make_prober(client, cfg, lambda role: runtime.engine(role))   # only the runtime calls it

    # #3920: the durable copy of every pool event (see app/runtime.py _stream_event). Its own quiet
    # logger: RedisStreamWorkQueue logs every enqueue at INFO, ~33k lines a day here.
    event_sink = None
    if _settings.orion_bus_enabled and _settings.event_stream_enabled:
        quiet = logging.getLogger("orion-gpu-pool.event_stream")
        quiet.setLevel(logging.WARNING)
        # The sink runs inside the runtime lock: socket timeouts on the client (the queue's own
        # from_url has none) and a hard wait_for bound, so a half-open connection cannot hang leasing.
        timeout = _settings.event_stream_timeout_sec
        stream_client = aioredis.from_url(_settings.orion_bus_url, decode_responses=False,
                                          socket_timeout=timeout, socket_connect_timeout=timeout)
        _event_stream = RedisStreamWorkQueue(_settings.orion_bus_url, client=stream_client,
                                             default_maxlen=_settings.event_stream_maxlen, logger_=quiet)
        stream_key = _settings.event_stream_key

        async def event_sink(env: BaseEnvelope) -> None:
            await asyncio.wait_for(_event_stream.enqueue(stream_key, env), timeout=timeout)

        logger.info("gpu_pool_event_stream ON key=%s maxlen=%s", stream_key, _settings.event_stream_maxlen)
    else:
        logger.info("gpu_pool_event_stream OFF (GPU_POOL_EVENT_STREAM_ENABLED=false or bus off)")

    runtime = PoolRuntime(
        cfg=cfg, profiles=profiles, store=_store, graph=build_lease_graph(lambda: cfg, saver), bus=_bus,
        prober=prober, mode=_settings.mode,
        service_name=_settings.service_name, announce_stale_sec=_settings.announce_stale_sec,
        probe_interval_sec=_settings.probe_interval_sec, probe_timeout_sec=_settings.probe_timeout_sec,
        state_publish_sec=_settings.state_publish_sec,
        replay_payload_max_bytes=_settings.replay_payload_max_bytes,
        value_order=ValueOrderConfig(enabled=_settings.value_order_enabled, margin=_settings.value_margin,
                                     aging_per_h=_settings.value_aging_per_h),
        operator_last=_settings.operator_last,
        shed_enabled=_settings.shed_enabled, orion_shed_enabled=_settings.orion_shed_enabled,
        orion_shed_caps=OrionShedCaps(max_ttl_sec=_settings.orion_shed_max_ttl_sec,
                                      max_sec_per_day=_settings.orion_shed_max_sec_per_day,
                                      min_gap_sec=_settings.orion_shed_min_gap_sec),
        orion_shed_ledger=PostgresOrionShedLedger(_pool),
        controller_alert=(make_notify_alert(_settings.notify_base_url, _settings.notify_api_token,
                                            source=_settings.service_name)
                          if _settings.controller_alert_enabled else None),
        fault_alert=(make_notify_alert(_settings.notify_base_url, _settings.notify_api_token,
                                       source=_settings.service_name, builder=build_fault_request)
                     if _settings.fault_alert_enabled else None),
        fault_alert_after_sec=_settings.fault_alert_after_sec, fault_realert_sec=_settings.fault_realert_sec,
        perception_alert=(make_notify_alert(_settings.notify_base_url, _settings.notify_api_token,
                                            source=_settings.service_name, builder=build_perception_request)
                          if _settings.perception_alert_enabled else None),
        perception_alert_held_sec_per_hour=_settings.perception_alert_held_sec_per_hour,
        perception_realert_sec=_settings.perception_realert_sec,
        event_stream=event_sink,
        short_system_cap_armed=_settings.short_system_cap_armed,
        body_session_yield=_settings.body_session_yield,
        debug_key=lambda: read_key(_settings.debug_key_path), debug_lanes=debug_lanes(_settings.debug_lanes, cfg),
        debug_idle_sec=_settings.debug_idle_sec,
        debug_alert=make_notify_alert(_settings.notify_base_url, _settings.notify_api_token,
                                      source=_settings.service_name, builder=build_debug_request))
    logger.info("gpu_pool_debug_lanes key_set=%s lanes=%s idle_sec=%s", key_ready(read_key(_settings.debug_key_path)),
                runtime.debug.caps or "none", _settings.debug_idle_sec)
    # Stage 5.7: every swap seat with a launch block is actuated; pause_actuation is the only stop.
    logger.info("gpu_pool_actuation mode=%s seats=%s", _settings.mode, sorted(runtime.actuated) or "none")
    from orion.gpu_pool.short_system_cap import below_system_hold_floor, SYSTEM_MAX_HOLD_FLOOR_SEC
    if below_system_hold_floor(cfg.defaults.system_max_hold_sec):
        if _settings.short_system_cap_armed:
            logger.warning(
                "gpu_pool_short_system_cap_armed system_max_hold_sec=%s floor=%s "
                "(new system holds limited to verify-live: smoke holders)",
                cfg.defaults.system_max_hold_sec, SYSTEM_MAX_HOLD_FLOOR_SEC,
            )
        else:
            logger.error(
                "gpu_pool_short_system_cap_unarmed_alarm system_max_hold_sec=%s floor=%s "
                "armed=false — refusing ALL new system holds until restored or "
                "GPU_POOL_SHORT_SYSTEM_CAP_ARMED=true",
                cfg.defaults.system_max_hold_sec, SYSTEM_MAX_HOLD_FLOOR_SEC,
            )
    # The actuator's replies are subscribed BEFORE start(): start() asks about a swap the previous
    # process left in flight, and the answer must not arrive to nobody. Lease RPCs start after it.
    results = Hunter(_cfg(), handler=_on_actuate_result, patterns=[GPU_POOL_ACTUATE_RESULT_CHANNEL])
    await results.start_background()
    _chassis.append(results)
    await runtime.start()

    for channel, handler in ((GPU_POOL_LEASE_REQUEST_CHANNEL, _on_lease),
                             (GPU_POOL_STATE_REQUEST_CHANNEL, _on_state),
                             (GPU_POOL_CONTROL_REQUEST_CHANNEL, _on_control),
                             (GPU_POOL_SHED_REQUEST_CHANNEL, _on_shed)):
        rabbit = Rabbit(_cfg(), request_channel=channel, handler=handler, concurrent_handlers=True)
        await rabbit.start_background()
        _chassis.append(rabbit)
    hunter = Hunter(_cfg(), handler=_on_announce, patterns=[LLM_WORKER_ANNOUNCE_CHANNEL])
    await hunter.start_background()
    _chassis.append(hunter)
    incidents = Hunter(_cfg(), handler=_on_incident, patterns=[HARDWARE_WATCH_INCIDENT_CHANNEL])
    await incidents.start_background()
    _chassis.append(incidents)
    reflex = Hunter(_cfg(), handler=_on_reflex_shed, patterns=[HARDWARE_WATCH_REFLEX_SHED_CHANNEL])
    await reflex.start_background()
    _chassis.append(reflex)
    body = Hunter(_cfg(), handler=_on_body_state, patterns=[BODY_STATE_CHANNEL])
    await body.start_background()
    _chassis.append(body)
    logger.info("gpu_pool_shed enabled=%s orion_shed_enabled=%s channels=%s", _settings.shed_enabled,
                _settings.orion_shed_enabled, [HARDWARE_WATCH_INCIDENT_CHANNEL, HARDWARE_WATCH_REFLEX_SHED_CHANNEL])
    logger.info("gpu_pool_body_session_yield enabled=%s channel=%s", _settings.body_session_yield,
                BODY_STATE_CHANNEL)
    _stop.clear()
    if any(spec.swap and spec.swap.guards for spec in cfg.roles.values()):
        _tasks.append(asyncio.create_task(_guards_forever(GuardReader(cabinet_url=_settings.cabinet_url))))
    else:
        runtime.guard_states = {g: None for g in SWAP_GUARDS}
    _tasks.append(asyncio.create_task(_tick_forever()))
    _tasks.append(asyncio.create_task(_prune_forever()))
    if _store.schema_degraded:
        _tasks.append(asyncio.create_task(_store.heal_forever(_stop)))
    logger.info("gpu_pool_ready channels=%s", [GPU_POOL_LEASE_REQUEST_CHANNEL, GPU_POOL_STATE_REQUEST_CHANNEL,
                                              GPU_POOL_CONTROL_REQUEST_CHANNEL, LLM_WORKER_ANNOUNCE_CHANNEL,
                                              GPU_POOL_ACTUATE_RESULT_CHANNEL, HARDWARE_WATCH_INCIDENT_CHANNEL,
                                              HARDWARE_WATCH_REFLEX_SHED_CHANNEL, GPU_POOL_SHED_REQUEST_CHANNEL])
    try:
        yield
    finally:
        _stop.set()
        if runtime is not None:
            await runtime.drain_alerts()
        for task in _tasks:
            task.cancel()
        await asyncio.gather(*_tasks, return_exceptions=True)
        for c in _chassis:
            try:
                await c.stop()
            except Exception:  # noqa: BLE001
                pass
        if _publisher is not None:
            await _publisher.stop()
        await client.aclose()
        if _bus is not None:
            await _bus.close()
        if _event_stream is not None:
            await _event_stream.client.aclose()  # passed in, so the queue's close() leaves it open
        if _store is not None:
            await _store.close()
        if _pool is not None:
            await _pool.close()


app = FastAPI(title="orion-gpu-pool", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    # hold_caps: H6 clocks (#3391 / #4305) plus short-cap arm/floor (PR #4454 r2). Exposed so a
    # short-cap smoke can capture the effective caps and so a forgotten below-floor edit alarms
    # without reading image files. ok stays True while the pool serves; the unarmed_alarm flag is
    # the checkable signal (docker healthcheck only probes HTTP reachability).
    hold_caps = None
    if runtime is not None:
        from orion.gpu_pool.short_system_cap import hold_caps_view

        d = runtime.cfg.defaults
        hold_caps = hold_caps_view(
            background_max_hold_sec=d.background_max_hold_sec,
            system_max_hold_sec=d.system_max_hold_sec,
            armed=runtime.short_system_cap_armed,
            floor_sec=float(d.hold_clawback_grace_sec),
        )
    return {"ok": runtime is not None, "service": _settings.service_name, "mode": _settings.mode,
            "config_digest": runtime.cfg.digest if runtime else None,
            "hold_caps": hold_caps,
            # state=degraded: serving, but the listed columns are held in memory only (lost on a
            # restart) -- apply the named operator migration or let the background retry heal it.
            "schema": _store.schema_status() if _store is not None else None,
            # degraded: seats whose lane controller keeps refusing with a reason a retry cannot fix
            # (orion/gpu_pool/controller_health.py) -- the pool serves, but cannot load/unload them. Each entry
            # in actuation.controller says why, since when, and what to do.
            "degraded": sorted(runtime.controller_health.degraded()) if runtime else [],
            "actuation": ({"seats": sorted(runtime.actuated), **runtime._paused_detail(),
                           "controller": runtime.controller_health.view()} if runtime else None),
            # Stage 7.3: roles above one hold -- configured max_holds, discovered slots, the limit in
            # force and why it is lower (scheduler.hold_cap). Pool state/Hub get holds/max_holds in 7.4.
            "holds": runtime.hold_limits() if runtime else None,
            # Gated debug lanes: which roles are out of Orion's work now, who opened them and until when.
            "debug_sessions": runtime.debug.view() if runtime else None,
            "shed": ({**runtime.shed_board.view(runtime.now(), runtime.shed_enabled).as_dict(),
                      "orion_self_shed": runtime.orion_shed.health()} if runtime else None)}


@app.get("/v1/lock-stats")
async def lock_stats() -> dict[str, Any]:
    """Per-op lock wait/hold since the previous call (then reset). An op with max_wait_ms in the
    seconds is what stalls lease RPCs; the log line gpu_pool_slow_lock names its phases."""
    if runtime is None:
        raise HTTPException(status_code=503, detail="not ready")
    return {"slow_threshold_ms": SLOW_LOCK_MS, "ops": runtime.lock_stats.drain()}


@app.get("/v1/pool")
async def pool_state() -> dict[str, Any]:
    """Read-only debug mirror of orion:gpu_pool:state, for curl from a shell."""
    if runtime is None:
        raise HTTPException(503, "starting")
    return (await runtime.snapshot()).model_dump(mode="json")


@app.get("/v1/leases/{lease_id}/history")
async def lease_history(lease_id: str) -> dict[str, Any]:
    if runtime is None:
        raise HTTPException(503, "starting")
    return {"lease_id": lease_id, "history": await runtime.history(lease_id)}
