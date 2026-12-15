from __future__ import annotations

import asyncio
import logging
import sys
import time
from typing import Optional

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly
from orion.core.bus.codec import OrionCodec

from .models import PowerEvent
from .settings import Settings, get_settings
from .ups_nis_client import NISUPSClient
from .ups_snmp_client import SNMPUPSClient

logger = logging.getLogger("orion-power-guard")


def build_ups_client(settings: Settings):
    """Pick NIS (USB/apcupsd) or SNMP (network card) from settings."""
    if settings.POWER_GUARD_UPS_BACKEND == "snmp":
        return SNMPUPSClient(
            host=settings.POWER_GUARD_UPS_HOST,
            community=settings.POWER_GUARD_SNMP_COMMUNITY,
            port=settings.POWER_GUARD_SNMP_PORT,
        )
    return NISUPSClient(host=settings.POWER_GUARD_UPS_HOST, port=3551)


# ─────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────

def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "[POWER_GUARD] %(asctime)s %(levelname)s - %(name)s - %(message)s"
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(handler)


# ─────────────────────────────────────────────
# Core monitor loop
# ─────────────────────────────────────────────

async def monitor_ups() -> None:
    settings = get_settings()

    logger.info(
        "Starting Orion Power Guard (%s) — service=%s version=%s node=%s ups=%s host=%s",
        settings.POWER_GUARD_UPS_BACKEND,
        settings.SERVICE_NAME,
        settings.SERVICE_VERSION,
        settings.POWER_GUARD_NODE_NAME,
        settings.POWER_GUARD_UPS_NAME,
        settings.POWER_GUARD_UPS_HOST,
    )

    bus = OrionBusAsync(url=settings.ORION_BUS_URL, enabled=settings.ORION_BUS_ENABLED, codec=OrionCodec())
    ups = build_ups_client(settings)

    poll_interval = settings.POWER_GUARD_POLL_INTERVAL_SEC
    grace_sec = settings.POWER_GUARD_ONBATTERY_GRACE_SEC

    on_battery_started_monotonic: Optional[float] = None
    last_on_battery: bool = False
    grace_event_sent: bool = False
    shutdown_task: Optional[asyncio.Task] = None

    if bus.enabled:
        await bus.connect()

    while True:
        try:
            status = await ups.get_status()
        except Exception:
            logger.exception(
                "Failed to read UPS status via %s; will retry.",
                settings.POWER_GUARD_UPS_BACKEND,
            )
            await asyncio.sleep(poll_interval)
            continue

        now_mono = time.monotonic()

        # Visible poll line each cycle so you can confirm readings
        logger.info(
            "UPS poll: raw=%s on_battery=%s charge=%s%% volts=%s",
            status.raw_status,
            status.on_battery,
            status.battery_charge_pct,
            status.line_voltage
        )

        # Transition ONLINE -> ONBATT
        if status.on_battery and not last_on_battery:
            on_battery_started_monotonic = now_mono
            grace_event_sent = False

            event = PowerEvent(
                kind="power.guard.on_battery",
                node=settings.POWER_GUARD_NODE_NAME,
                ups_name=settings.POWER_GUARD_UPS_NAME,
                status=status,
                details={"message": "UPS switched to battery"},
            )
            await _publish_event(bus, settings, settings.CHANNEL_POWER_EVENTS, event)
            logger.warning(
                "UPS switched to battery for node=%s; starting grace timer (%.1fs).",
                settings.POWER_GUARD_NODE_NAME,
                grace_sec,
            )

        # While ONBATT, check if grace period elapsed
        if status.on_battery and on_battery_started_monotonic is not None:
            elapsed = now_mono - on_battery_started_monotonic
            if elapsed >= grace_sec and not grace_event_sent:
                grace_event_sent = True

                event = PowerEvent(
                    kind="power.guard.grace_elapsed",
                    node=settings.POWER_GUARD_NODE_NAME,
                    ups_name=settings.POWER_GUARD_UPS_NAME,
                    status=status,
                    details={
                        "message": (
                            "UPS on battery beyond grace period; "
                            "consider graceful shutdown"
                        ),
                        "elapsed_sec": elapsed,
                    },
                )
                await _publish_event(bus, settings, settings.CHANNEL_POWER_EVENTS, event)

                logger.error(
                    "UPS on battery beyond grace period (elapsed=%.1fs >= %.1fs).",
                    elapsed,
                    grace_sec,
                )

            # Retry every poll cycle (not just once) while still on battery past
            # grace, as long as no attempt is currently in flight -- a single
            # transient SSH/network failure must not permanently forfeit the
            # shutdown for the rest of the outage. Runs in a thread so a slow
            # SSH round-trip can't stall this loop's next poll or the
            # independent heartbeat chassis.
            if (
                elapsed >= grace_sec
                and settings.POWER_GUARD_ENABLE_SHUTDOWN
                and (shutdown_task is None or shutdown_task.done())
            ):
                shutdown_task = asyncio.create_task(
                    _attempt_shutdown(bus, settings, status, elapsed)
                )

        # Transition ONBATT -> ONLINE
        if not status.on_battery and last_on_battery:
            on_battery_started_monotonic = None
            grace_event_sent = False

            event = PowerEvent(
                kind="power.guard.restored",
                node=settings.POWER_GUARD_NODE_NAME,
                ups_name=settings.POWER_GUARD_UPS_NAME,
                status=status,
                details={"message": "Utility power restored"},
            )
            await _publish_event(bus, settings, settings.CHANNEL_POWER_EVENTS, event)
            logger.info(
                "Utility power restored for node=%s.", settings.POWER_GUARD_NODE_NAME
            )

        last_on_battery = status.on_battery

        await asyncio.sleep(poll_interval)


def _source(settings) -> ServiceRef:
    return ServiceRef(
        name=settings.SERVICE_NAME,
        version=settings.SERVICE_VERSION,
        node=settings.POWER_GUARD_NODE_NAME,
    )


async def _publish_event(bus: OrionBusAsync, settings, channel: str, event: PowerEvent) -> None:
    if not getattr(bus, "enabled", False):
        logger.info(f"Bus disabled; skipping publish for event kind={event.kind}")
        return

    payload = event.model_dump(mode="json")
    envelope = BaseEnvelope(
        kind="power.guard.event",
        source=_source(settings),
        payload=payload,
    )
    try:
        await bus.publish(channel, envelope)
        logger.info(f"Published power event kind={event.kind} channel={channel}")
    except Exception:
        logger.exception(f"Failed to publish power event kind={event.kind} channel={channel}")


def _run_shutdown(cmd: str) -> tuple[bool, str]:
    """Run the (blocking) shutdown command. Returns (success, detail) instead
    of just logging, so the caller can publish the outcome to the bus --
    previously a failed shutdown attempt was indistinguishable from a
    successful one to anything watching orion:power:events."""
    import subprocess

    logger.warning(f"Executing shutdown command: {cmd}")
    try:
        subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True, timeout=30)
        logger.warning("Shutdown command executed successfully.")
        return True, "shutdown command executed successfully"
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or "").strip()
        detail = f"shutdown command failed (exit={exc.returncode}): {stderr or exc}"
        logger.error(detail)
        return False, detail
    except subprocess.TimeoutExpired:
        detail = "shutdown command timed out after 30s"
        logger.error(detail)
        return False, detail
    except Exception as exc:
        logger.exception("Unexpected error while running shutdown command.")
        return False, f"unexpected error running shutdown command: {exc}"


async def _attempt_shutdown(
    bus: OrionBusAsync, settings, status, elapsed_sec: float
) -> None:
    """Run the shutdown command off the event loop thread (a live SSH round-trip
    can take real seconds -- running it inline previously would have stalled
    this poll loop and the independent heartbeat chassis for that long), then
    publish the outcome so a failed attempt is visible on the bus instead of
    silently indistinguishable from a successful one."""
    success, detail = await asyncio.to_thread(_run_shutdown, settings.POWER_GUARD_SHUTDOWN_CMD)
    event = PowerEvent(
        kind="power.guard.shutdown_issued" if success else "power.guard.shutdown_failed",
        node=settings.POWER_GUARD_NODE_NAME,
        ups_name=settings.POWER_GUARD_UPS_NAME,
        status=status,
        details={"message": detail, "elapsed_sec": elapsed_sec},
    )
    await _publish_event(bus, settings, settings.CHANNEL_POWER_EVENTS, event)


def build_heartbeat_chassis(settings=None) -> HeartbeatOnly:
    """Own, independent bus connection publishing SystemHealthV1 to orion:system:health
    every HEARTBEAT_INTERVAL_SEC. Deliberately separate from the `bus` connection
    monitor_ups() owns for on_battery/grace_elapsed/restored event publishes (see
    docs/superpowers/specs/2026-07-24-service-heartbeat-node-telemetry-design.md). Power Guard
    has no FastAPI app/lifespan -- the chassis is started/stopped around monitor_ups() in
    _main_async() instead."""
    s = settings if settings is not None else get_settings()
    return HeartbeatOnly(
        ChassisConfig(
            service_name=s.SERVICE_NAME,
            service_version=s.SERVICE_VERSION,
            node_name=s.POWER_GUARD_NODE_NAME,
            bus_url=s.ORION_BUS_URL,
            bus_enabled=s.ORION_BUS_ENABLED,
            heartbeat_interval_sec=s.HEARTBEAT_INTERVAL_SEC,
        )
    )


SHUTDOWN_KEY_PATH = "/etc/powerguard/ssh_key"


def shutdown_key_problem(settings, key_path: str = SHUTDOWN_KEY_PATH) -> Optional[str]:
    """Why an armed shutdown cannot work, or None. Checked at boot so a bad key mount is loud.

    If the host file named by POWER_GUARD_SSH_KEY_HOST_PATH is missing when the container starts,
    Docker creates an empty directory in its place, and ssh -i fails only when the UPS is on battery.
    """
    import os

    # The mount is the check, not the command text. A rewritten POWER_GUARD_SHUTDOWN_CMD that no
    # longer mentions the path used to hide a missing key until the UPS was already on battery.
    if not settings.POWER_GUARD_ENABLE_SHUTDOWN:
        return None
    if not os.path.isfile(key_path):
        return (f"shutdown is armed but {key_path} is not a file (is POWER_GUARD_SSH_KEY_HOST_PATH on the host "
                f"a real key file?); the host will NOT be shut down on power loss")
    return None


async def _main_async() -> None:
    settings = get_settings()
    problem = shutdown_key_problem(settings)
    if problem:
        logger.error("power_guard_shutdown_key_missing %s", problem)
    heartbeat_chassis: Optional[HeartbeatOnly] = None
    try:
        heartbeat_chassis = build_heartbeat_chassis(settings)
        await heartbeat_chassis.start_background()
        logger.info(
            "system_health_heartbeat_started service=%s interval_sec=%s",
            settings.SERVICE_NAME,
            settings.HEARTBEAT_INTERVAL_SEC,
        )
    except Exception:
        logger.exception("system_health_heartbeat_start_failed")
        heartbeat_chassis = None
    try:
        await monitor_ups()
    finally:
        if heartbeat_chassis is not None:
            try:
                await heartbeat_chassis.stop()
            except Exception:
                logger.exception("system_health_heartbeat_stop_error")


def main() -> None:
    setup_logging()
    try:
        asyncio.run(_main_async())
    except KeyboardInterrupt:
        logger.info("Power Guard service interrupted; exiting.")


if __name__ == "__main__":
    main()
