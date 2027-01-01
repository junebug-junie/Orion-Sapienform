"""Hub hands over what Juniper says while a turn runs; the running turn reads it at its next step.

The motor has no bus credentials, so this listener puts the message where the motor's hook can read it
(orion/fcc/interject.py). Design: docs/superpowers/specs/2026-12-29-quick-ack-design.md, part 4.
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from typing import Any

from pydantic import ValidationError

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.resilience import run_subscription
from orion.fcc import interject
from orion.schemas.harness_finalize import HarnessRunInterjectResultV1, HarnessRunInterjectV1

from .not_kept_turns import stop_keeping
from .settings import settings

logger = logging.getLogger("orion-harness-governor.interject")


def apply_interject(request: HarnessRunInterjectV1) -> HarnessRunInterjectResultV1:
    """Never says yes to a message no turn will be offered: Hub runs a refused one as its own turn."""
    def result(accepted: bool, reason: str | None = None) -> HarnessRunInterjectResultV1:
        return HarnessRunInterjectResultV1(chat_correlation_id=request.chat_correlation_id,
                                           message_id=request.message_id, accepted=accepted, reason=reason)

    chat_id, message_id = request.chat_correlation_id, request.message_id
    if request.op == "keep_nothing":
        stop_keeping(chat_id)
        return result(True)
    if request.op == "withdraw":
        if interject.withdraw(chat_id, message_id):
            return result(True)
        state = interject.status(chat_id, message_id)
        # not_started: there is no mailbox, so the turn that had one may be over and may have read it.
        return result(False, "too_late") if state == "taken" else result(True, "not_started" if state == "absent" else None)
    if (request.message is None or request.message.id != message_id
            or len(request.message.text) > interject.TEXT_MAX_CHARS):
        return result(False, "invalid")
    if interject.put(chat_id, request.message.model_dump(mode="json")):
        return result(True)
    return result(False, "closed" if interject.status(chat_id) == "closed" else "not_started")


async def handle_interject_message(bus: OrionBusAsync, raw_msg: dict[str, Any]) -> None:
    decoded = bus.codec.decode(raw_msg.get("data"))
    if not decoded.ok:
        logger.warning("interject decode failed: %s", decoded.error)
        return
    env = decoded.envelope
    if env.kind != "harness.run.interject.v1" or not env.reply_to:
        logger.warning("interject ignored kind=%s reply_to=%s", env.kind, bool(env.reply_to))
        return
    payload = env.payload if isinstance(env.payload, dict) else {}
    try:
        result = await asyncio.to_thread(apply_interject, HarnessRunInterjectV1.model_validate(payload))
    except (ValidationError, ValueError, OSError) as exc:
        logger.warning("interject failed chat=%s error=%s", payload.get("chat_correlation_id"), type(exc).__name__)
        result = HarnessRunInterjectResultV1(
            chat_correlation_id=str(payload.get("chat_correlation_id") or ""), message_id=str(payload.get("message_id") or ""),
            accepted=False, reason="error" if isinstance(exc, OSError) else "invalid")
    logger.info("interject chat=%s op=%s message=%s accepted=%s reason=%s", result.chat_correlation_id, payload.get("op"),
                result.message_id, result.accepted, result.reason)
    await bus.publish(env.reply_to, BaseEnvelope(
        kind="harness.run.interject.result.v1",
        source=ServiceRef(name=settings.service_name, node=settings.node_name, version=settings.service_version),
        correlation_id=env.correlation_id, payload=result.model_dump(mode="json")))


async def run_interject_worker(stop_event: Any | None = None) -> None:
    if not settings.orion_bus_enabled or not settings.orion_harness_governor_enabled:
        logger.info("interject worker idle (bus/governor disabled)")
        return
    bus = OrionBusAsync(url=settings.orion_bus_url)
    await bus.connect()
    logger.info("starting interject channel=%s", settings.channel_harness_run_interject)

    async def handle(msg: dict[str, Any]) -> None:
        try:
            await handle_interject_message(bus, msg)
        except Exception:  # noqa: BLE001 - one bad message does not end the listener
            logger.exception("unhandled interject worker error")

    try:
        await run_subscription(bus, settings.channel_harness_run_interject, handle, stop_event=stop_event,
                               name="harness-governor-interject")
    finally:
        with suppress(Exception):
            await bus.close()
