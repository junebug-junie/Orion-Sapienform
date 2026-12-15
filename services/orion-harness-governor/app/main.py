from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import ServiceRef
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly
from orion.core.bus.rpc_health_publish import RpcHealthPublisher

from orion.harness.fcc_warm_pool import WarmPoolConfig, get_warm_pool, start_warm_pool, stop_warm_pool

from .bus_listener import run_bus_worker
from .cancel_listener import run_cancel_worker
from .claude_tools_listener import run_claude_tools_worker
from .sandbox_sync_loop import run_sandbox_sync_loop
from .settings import settings

logging.basicConfig(
    level=logging.INFO,
    format="[ORION-HARNESS-GOV] %(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("orion-harness-governor.main")


def build_heartbeat_chassis() -> HeartbeatOnly:
    """Own, independent bus connection publishing SystemHealthV1 to orion:system:health
    every heartbeat_interval_sec. Deliberately separate from run_bus_worker/run_cancel_worker's
    own bus connections (see docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md)."""
    return HeartbeatOnly(
        ChassisConfig(
            service_name=settings.service_name,
            service_version=settings.service_version,
            node_name=settings.node_name,
            bus_url=settings.orion_bus_url,
            bus_enabled=settings.orion_bus_enabled,
            heartbeat_interval_sec=settings.heartbeat_interval_sec,
        )
    )


def build_rpc_health_publisher(bus_getter) -> RpcHealthPublisher:
    return RpcHealthPublisher(
        enabled=settings.rpc_health_publish_enabled,
        bus_getter=bus_getter,
        service=settings.service_name,
        node=settings.node_name,
        instance="main",
        source=ServiceRef(name=settings.service_name, version=settings.service_version, node=settings.node_name),
        interval_sec=settings.rpc_health_publish_interval_sec,
        include_channel_latency=settings.rpc_health_channel_latency_enabled,
    )


async def start_fcc_warm_pool() -> None:
    """Start the chat warm pool; on any failure log it and leave turns on the spawn path."""
    try:
        await start_warm_pool(
            WarmPoolConfig.from_runtime_env(
                size=settings.harness_fcc_chat_warm_pool_size,
                max_turns=settings.harness_fcc_chat_warm_pool_max_turns,
                max_age_sec=settings.harness_fcc_chat_warm_pool_max_age_sec,
                warm_model_label=settings.harness_fcc_chat_warm_pool_model_label,
                relay_port=settings.harness_fcc_chat_warm_pool_relay_port,
                spawn_timeout_sec=settings.harness_fcc_chat_warm_pool_spawn_timeout_sec,
                clear_timeout_sec=settings.harness_fcc_chat_warm_pool_clear_timeout_sec,
            )
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("fcc_warm_pool_start_failed -- chat turns will spawn per turn")


def drain_grace_problem() -> str | None:
    """Docker SIGKILLs at the stop grace period; a drain that cannot fit inside it is silently void."""
    drain = max(settings.harness_shutdown_drain_sec_chat, settings.harness_shutdown_drain_sec_agent)
    if drain > 0 and settings.harness_stop_grace_sec < drain + 60:
        return (
            f"HARNESS_STOP_GRACE_SEC={settings.harness_stop_grace_sec:g} is shorter than the longest drain "
            f"({drain:g}s) + 60s: Docker will SIGKILL mid-drain. Raise it or lower HARNESS_SHUTDOWN_DRAIN_SEC_*."
        )
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    problem = drain_grace_problem()
    if problem:
        logger.error("governor_drain_exceeds_stop_grace %s", problem)
    logger.info(
        "Starting orion-harness-governor service=%s v=%s port=%s",
        settings.service_name,
        settings.service_version,
        settings.port,
    )
    logger.info(
        "harness_internal_source_fetches_enabled=%s",
        str(settings.harness_internal_source_fetches_enabled).lower(),
    )
    app.state.bus_stop_event = asyncio.Event()
    # Two independent dispatch loops, same code, one per compute lane -- see
    # bus_listener.run_bus_worker's docstring. A long agent-lane turn
    # (curiosity, Mode=Agent+Compute=Agent) and a chat-lane turn each get
    # their own queue now, instead of sharing the one line that let a
    # 40-minute agent-lane run silently block real chat (confirmed live
    # 2026-09-07). Each still opens its own dedicated pubsub connection (that
    # is what actually lets the two loops poll independently) but they share
    # ONE command connection for replies/artifacts, so this is one extra bus
    # connection overall, not two. `lane=` alone decides the channel -- see
    # `_LANE_DEFAULT_CHANNELS` -- so these two calls cannot pass a
    # mismatched lane/channel pair.
    # `enabled=` explicit, not the class default of True: OrionBusAsync.connect()
    # only no-ops on a disabled bus if `.enabled` actually reflects settings --
    # run_bus_worker's own enabled checks (inside the tasks below) never even
    # run until AFTER this line, so without this a disabled bus would still
    # open a real connection right here.
    app.state.dispatch_bus = OrionBusAsync(url=settings.orion_bus_url, enabled=settings.orion_bus_enabled)
    await app.state.dispatch_bus.connect()
    # RPC-health publish from the dispatch bus: every rpc_request the handlers make
    # (cortex-exec :background finalize, substrate appraisal) records here, and
    # bus_listener.record_fcc_hop adds the FCC subprocess leg as fcc:<role>.
    app.state.rpc_health_publisher = build_rpc_health_publisher(lambda: app.state.dispatch_bus)
    if settings.orion_bus_enabled:
        app.state.rpc_health_publisher.start()
    # KNOWN RISK, not fixed here: both loops' `claude -p` subprocesses run
    # against the SAME shared checkout (HARNESS_FCC_WORKSPACE), protected only
    # by orion/fcc/turn_lock.py's SHARED (non-exclusive) lock. That lock was
    # designed for the rare hub-bridge-vs-governor case; this split makes
    # governor-vs-governor concurrency (a real chat turn overlapping a
    # curiosity investigation) the COMMON case instead. Neither lock nor
    # workspace changed here -- true per-turn workspace isolation is a
    # separate, larger change. See this PR's report for the tradeoff.
    app.state.bus_task_chat = asyncio.create_task(
        run_bus_worker(
            stop_event=app.state.bus_stop_event, lane="chat", bus=app.state.dispatch_bus,
            drain_sec=settings.harness_shutdown_drain_sec_chat,
        )
    )
    app.state.bus_task_agent = asyncio.create_task(
        run_bus_worker(
            stop_event=app.state.bus_stop_event, lane="agent", bus=app.state.dispatch_bus,
            drain_sec=settings.harness_shutdown_drain_sec_agent,
        )
    )
    # Own stop flag: a cancel (durable-runs stopping an attempt) must still reach a turn that is
    # draining, so this listener stops only after both lanes have finished draining.
    app.state.cancel_stop_event = asyncio.Event()
    app.state.cancel_task = asyncio.create_task(run_cancel_worker(app.state.cancel_stop_event))
    # Claude's tools in Hub chat (Patch 1b, app/claude_tools_listener.py): its own bus connection and stop flag.
    app.state.claude_tools_stop_event = asyncio.Event()
    app.state.claude_tools_task = asyncio.create_task(run_claude_tools_worker(app.state.claude_tools_stop_event))
    # Warm Claude Code pool for chat replies (spec L5). Started in the background so
    # a slow MCP start-up never delays the governor's readiness; until a slot is
    # warm, chat turns simply spawn as before.
    app.state.fcc_warm_pool_task = None
    if settings.harness_fcc_chat_warm_pool_enabled and settings.orion_harness_governor_enabled:
        app.state.fcc_warm_pool_task = asyncio.create_task(start_fcc_warm_pool())
    # Sandbox git sync (issue #4358): here, not in the Hub. Skips itself while a turn holds the lock.
    app.state.sandbox_sync_stop_event = asyncio.Event()
    app.state.sandbox_sync_task = asyncio.create_task(run_sandbox_sync_loop(app.state.sandbox_sync_stop_event))
    app.state.heartbeat_chassis = build_heartbeat_chassis()
    try:
        await app.state.heartbeat_chassis.start_background()
        logger.info(
            "system_health_heartbeat_started service=%s interval_sec=%s",
            settings.service_name,
            settings.heartbeat_interval_sec,
        )
    except Exception as exc:
        logger.warning("system_health_heartbeat_start_failed error=%s", exc)
        app.state.heartbeat_chassis = None
    yield
    app.state.sandbox_sync_stop_event.set()
    sync_task = getattr(app.state, "sandbox_sync_task", None)
    if sync_task is not None and not sync_task.done():
        sync_task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await sync_task
    app.state.bus_stop_event.set()
    # Let the lanes drain (each worker cancels its own leftovers after its budget). The slack
    # covers the loop noticing the stop flag and the final cancel.
    lanes = {app.state.bus_task_chat, app.state.bus_task_agent}
    _, pending = await asyncio.wait(
        lanes, timeout=max(settings.harness_shutdown_drain_sec_chat, settings.harness_shutdown_drain_sec_agent) + 15
    )
    for task in pending:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    app.state.claude_tools_stop_event.set()
    claude_tools_task = getattr(app.state, "claude_tools_task", None)
    if claude_tools_task is not None:
        claude_tools_task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await claude_tools_task
    app.state.cancel_stop_event.set()
    cancel_task = getattr(app.state, "cancel_task", None)
    if cancel_task is not None:
        cancel_task.cancel()
        with suppress(asyncio.CancelledError):
            await cancel_task
    warm_task = getattr(app.state, "fcc_warm_pool_task", None)
    if warm_task is not None and not warm_task.done():
        warm_task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await warm_task
    with suppress(Exception):
        await stop_warm_pool()
    publisher = getattr(app.state, "rpc_health_publisher", None)
    if publisher is not None:
        await publisher.stop()
    dispatch_bus = getattr(app.state, "dispatch_bus", None)
    if dispatch_bus is not None:
        with suppress(Exception):
            await dispatch_bus.close()
    heartbeat_chassis = getattr(app.state, "heartbeat_chassis", None)
    if heartbeat_chassis is not None:
        try:
            await heartbeat_chassis.stop()
        except Exception as exc:
            logger.warning("system_health_heartbeat_stop_error error=%s", exc)


app = FastAPI(title="Orion Harness Governor", lifespan=lifespan, version=settings.service_version)


def _lane_alive(task: "asyncio.Task | None") -> bool | None:
    """None means "not applicable" (bus/governor disabled by config -- the
    loop returning immediately is expected, not a crash). True/False is only
    meaningful when the bus and governor are actually supposed to be running,
    so a dashboard or alert built on this field can't mistake "turned off on
    purpose" for "the dispatch loop died"."""
    if not settings.orion_bus_enabled or not settings.orion_harness_governor_enabled:
        return None
    return task is not None and not task.done()


def _task_alive(task: "asyncio.Task | None") -> bool:
    return task is not None and not task.done()


def _warm_pool_status() -> dict | None:
    pool = get_warm_pool()
    if pool is not None:
        return pool.status()
    from orion.harness import fcc_warm_pool

    if fcc_warm_pool.LAST_START_ERROR:
        return {"running": False, "start_error": fcc_warm_pool.LAST_START_ERROR}
    return None


@app.get("/sandbox-sync")
async def sandbox_sync_status() -> JSONResponse:
    """Last sandbox sync attempt and last success (orion/fcc/sandbox_sync.py), run by this service."""
    from orion.fcc.sandbox_sync import last_sync_state, read_sync_state_file

    from .sandbox_sync_loop import workspace

    # The file holds the newest verdict from any process (this loop or a deploy's docker exec).
    return JSONResponse({"this_process": last_sync_state(), "last_written": read_sync_state_file(workspace())})


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse(
        {
            "ok": True,
            "service": settings.service_name,
            "version": settings.service_version,
            "bus_enabled": settings.orion_bus_enabled,
            "governor_enabled": settings.orion_harness_governor_enabled,
            "channel_harness_run_request": settings.channel_harness_run_request,
            "channel_harness_run_request_agent": settings.channel_harness_run_request_agent,
            # A done-but-not-cancelled task, while bus+governor are both
            # enabled, means that lane's dispatch loop died silently -- worth
            # surfacing directly rather than only as an absence of processed
            # turns some time later. `null` here means disabled by config,
            # not a crash -- see `_lane_alive`.
            "lane_chat_alive": _lane_alive(getattr(app.state, "bus_task_chat", None)),
            "lane_agent_alive": _lane_alive(getattr(app.state, "bus_task_agent", None)),
            # Warm chat pool (spec L5): slot states, hit/miss/respawn counters.
            # null = disabled or not started (chat turns spawn per turn).
            "fcc_warm_pool": _warm_pool_status(),
            # Claude's tools broker (Patch 1b). null = bus disabled.
            "claude_tools_alive": (None if not settings.orion_bus_enabled
                                   else _task_alive(getattr(app.state, "claude_tools_task", None))),
            "claude_tools_enabled": settings.claude_tools_enabled,
        }
    )


@app.get("/")
async def root() -> JSONResponse:
    return JSONResponse({"service": settings.service_name, "status": "ok"})
