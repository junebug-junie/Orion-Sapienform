from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any, Optional

from fastapi import FastAPI
from loguru import logger

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly
from orion.core.bus.resilience import run_subscription

from . import grammar_emit
from .dispatcher import FrameDispatcher
from .expectation import ExpectationCache
from .metrics import RouterMetrics, make_health_details
from .policy import FrameDispatchPolicy
from .settings import Settings
from .state import RouterState


class FrameRouterService:
    def __init__(
        self,
        settings: Settings | None = None,
        bus: OrionBusAsync | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.bus = bus or OrionBusAsync(
            url=self.settings.ORION_BUS_URL,
            enforce_catalog=self.settings.ORION_BUS_ENFORCE_CATALOG,
        )
        self.state = RouterState()
        self.metrics = RouterMetrics()
        self.policy: FrameDispatchPolicy | None = None
        self.dispatcher: FrameDispatcher | None = None
        self._frames_task: Optional[asyncio.Task] = None
        self._reply_task: Optional[asyncio.Task] = None
        self._timeout_task: Optional[asyncio.Task] = None
        self._expectation_task: Optional[asyncio.Task] = None
        self._organ_task: Optional[asyncio.Task] = None
        self._expectation_redis: Any = None
        # One cache serves expectation steering and the experiment override;
        # it runs when either is on and answers False for the one that is off.
        self.expectation: ExpectationCache | None = (
            ExpectationCache(
                refresh_sec=self.settings.ROUTER_EXPECTATION_REFRESH_SEC,
                expectation_enabled=self.settings.ROUTER_EXPECTATION_STEERING_ENABLED,
                experiment_enabled=self.settings.ROUTER_EXPERIMENT_OVERRIDE_ENABLED,
            )
            if self.settings.ROUTER_EXPECTATION_STEERING_ENABLED or self.settings.ROUTER_EXPERIMENT_OVERRIDE_ENABLED
            else None
        )
        self._shutdown = asyncio.Event()

    async def start(self) -> None:
        logger.remove()
        logger.add(lambda m: print(m, end=""), level=self.settings.LOG_LEVEL)

        self.policy = FrameDispatchPolicy.load(self.settings, expectation=self.expectation)
        self.dispatcher = FrameDispatcher(
            settings=self.settings,
            policy=self.policy,
            state=self.state,
            metrics=self.metrics,
            bus=self.bus,
        )

        await self.bus.connect()
        self._shutdown.clear()
        self._frames_task = asyncio.create_task(self._frames_loop())
        self._reply_task = asyncio.create_task(self._reply_loop())
        self._timeout_task = asyncio.create_task(self._timeout_loop())
        if self.settings.VISION_ORGAN_GRAMMAR_ENABLED:
            # Expected streams = the policy file's `streams:` block. A listed stream
            # that never sends a frame is reported as absent, not as calm.
            # A selected-frames-only stream (require_selection, e.g. orion-body)
            # is silent between drives by design, so it is not expected to deliver.
            grammar_emit.install_recorder(
                sid
                for sid, cfg in self.policy.streams_cfg.items()
                if (cfg or {}).get("enabled", True) and (cfg or {}).get("require_selection") is None
            )
            self._organ_task = asyncio.create_task(
                grammar_emit.run_window_publisher(
                    self.bus,
                    router=self.settings.SERVICE_NAME,
                    window_sec=self.settings.VISION_ORGAN_WINDOW_SEC,
                    stop=self._shutdown,
                )
            )
        if self.expectation is not None:
            # Own client on the bus Redis (where orion:vision:expect:<stream_id>
            # lives). Plain redis-py, not the bus codec: this is a key read, not
            # a message.
            import redis.asyncio as aioredis

            self._expectation_redis = aioredis.from_url(
                self.settings.ORION_BUS_URL, socket_timeout=2.0, socket_connect_timeout=2.0
            )
            self._expectation_task = asyncio.create_task(
                self.expectation.run(self._expectation_redis, self._shutdown)
            )
        logger.info(f"[FRAME-ROUTER] Started → {self.settings.CHANNEL_FRAMES_IN}")

    async def stop(self) -> None:
        self._shutdown.set()
        for task in (
            self._frames_task,
            self._reply_task,
            self._timeout_task,
            self._expectation_task,
            self._organ_task,
        ):
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        if self._expectation_redis is not None:
            try:
                await self._expectation_redis.aclose()
            except Exception:
                pass
        await self.bus.close()

    async def _frames_loop(self) -> None:
        assert self.dispatcher is not None
        await run_subscription(
            self.bus,
            self.settings.CHANNEL_FRAMES_IN,
            self._handle_frame_msg,
            stop_event=self._shutdown,
            name="vision-frame-router.frames",
        )

    def _handle_frame_msg(self, msg: dict[str, Any]) -> None:
        # Dispatch runs in its own task so a slow frame does not hold up the stream.
        data = msg.get("data")
        if not data:
            return
        decoded = self.bus.codec.decode(data)
        if decoded.ok and decoded.envelope:
            _spawn(self.dispatcher.handle_frame_envelope(decoded.envelope))
        elif not decoded.ok:
            self.metrics.decode_errors_total += 1
            self.metrics.last_error = f"frame_decode_error: {decoded.error}"
            logger.warning(f"[FRAME-ROUTER] frame decode failed: {decoded.error}")

    async def _reply_loop(self) -> None:
        assert self.dispatcher is not None
        await run_subscription(
            self.bus,
            f"{self.settings.CHANNEL_REPLY_PREFIX}:*",
            self._handle_reply_msg,
            stop_event=self._shutdown,
            name="vision-frame-router.replies",
            patterns=True,
        )

    def _handle_reply_msg(self, msg: dict[str, Any]) -> None:
        data = msg.get("data")
        if not data:
            return
        decoded = self.bus.codec.decode(data)
        if decoded.ok and decoded.envelope:
            _spawn(self.dispatcher.handle_reply_envelope(decoded.envelope))
        elif not decoded.ok:
            self.metrics.decode_errors_total += 1
            self.metrics.last_error = f"reply_decode_error: {decoded.error}"
            logger.warning(f"[FRAME-ROUTER] reply decode failed: {decoded.error}")

    async def _timeout_loop(self) -> None:
        assert self.dispatcher is not None
        while not self._shutdown.is_set():
            try:
                await self.dispatcher.sweep_timeouts(now=time.time())
            except Exception as exc:
                logger.warning(f"[FRAME-ROUTER] timeout sweep failed: {exc}")
            await asyncio.sleep(1.0)

    def health_details(self) -> dict[str, Any]:
        """`details` for the SystemHealthV1 heartbeat (see build_heartbeat_chassis)."""
        return make_health_details(
            router_enabled=self.settings.ROUTER_ENABLED,
            dry_run=self.settings.DRY_RUN,
            policy_path=self.settings.ROUTER_POLICY_PATH,
            metrics=self.metrics,
            state=self.state,
            experiment_override_streams=self.expectation.experiment_streams() if self.expectation else [],
        )

    def metrics_snapshot(self) -> dict[str, Any]:
        return {
            **asdict(self.metrics),
            "inflight_total": self.state.inflight_total(),
            "pending_count": len(self.state.pending),
            "router_enabled": self.settings.ROUTER_ENABLED,
            "dry_run": self.settings.DRY_RUN,
            "policy_path": self.settings.ROUTER_POLICY_PATH,
            "expectation_steering_enabled": self.settings.ROUTER_EXPECTATION_STEERING_ENABLED,
            "expectation_open_streams": self.expectation.open_streams() if self.expectation else [],
            "expectation_refresh_failures": self.expectation.refresh_failures if self.expectation else 0,
            "experiment_override_enabled": self.settings.ROUTER_EXPERIMENT_OVERRIDE_ENABLED,
            "experiment_override_streams": self.expectation.experiment_streams() if self.expectation else [],
            "experiment_override_no_ttl_refusals": (
                self.expectation.experiment_no_ttl_refusals if self.expectation else 0
            ),
            "vision_organ_grammar_enabled": grammar_emit.get_recorder() is not None,
        }


service = FrameRouterService()


def _log_task_failure(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        service.metrics.last_error = f"background_task_error: {exc}"
        logger.error(f"[FRAME-ROUTER] background task failed: {exc}")


def _spawn(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    task.add_done_callback(_log_task_failure)
    return task


heartbeat_chassis: HeartbeatOnly | None = None


def build_heartbeat_chassis() -> HeartbeatOnly:
    """Standard SystemHealthV1 heartbeat (orion:system:health) on its own bus
    connection, separate from `service.bus` (frames/replies). Replaces the old
    FrameRouterService._health_loop, which sent no node at all (equilibrium keyed it
    `vision-frame-router@unknown`). The router counters still ride in `details`.
    Pattern: docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md."""
    s = service.settings
    return HeartbeatOnly(
        ChassisConfig(
            service_name=s.SERVICE_NAME,
            service_version=s.SERVICE_VERSION,
            node_name=s.NODE_NAME,
            bus_url=s.ORION_BUS_URL,
            heartbeat_interval_sec=s.HEALTH_INTERVAL_SECONDS,
            health_channel=s.CHANNEL_SYSTEM_HEALTH,
        ),
        heartbeat_details=service.health_details,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global heartbeat_chassis
    await service.start()
    # A heartbeat failure is logged, never fatal: frames keep routing.
    try:
        chassis = build_heartbeat_chassis()
        await chassis.start_background()
        heartbeat_chassis = chassis
        logger.info(
            f"[FRAME-ROUTER] system_health_heartbeat_started node={service.settings.NODE_NAME} "
            f"interval_sec={service.settings.HEALTH_INTERVAL_SECONDS}"
        )
    except Exception as exc:
        logger.warning(f"[FRAME-ROUTER] system_health_heartbeat_start_failed error={exc}")
        heartbeat_chassis = None
    try:
        yield
    finally:
        if heartbeat_chassis is not None:
            try:
                await heartbeat_chassis.stop()
            except Exception as exc:
                logger.warning(f"[FRAME-ROUTER] system_health_heartbeat_stop_error error={exc}")
            heartbeat_chassis = None
        await service.stop()


app = FastAPI(title="Orion Vision Frame Router", version="0.1.0", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    return service.metrics_snapshot()
