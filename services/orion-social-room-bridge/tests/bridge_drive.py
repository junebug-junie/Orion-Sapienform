"""Drives one CallSyne message through the bridge: taken in, then answered by the chat lane, with no waiting."""
from __future__ import annotations

import asyncio
from typing import Any


async def exchange_async(svc: Any, payload: dict) -> dict:
    svc.answers.post_waits = svc.answers.row_waits = ()
    took = await svc.accept(payload)
    if took["status"] != "accepted":
        return took
    [key] = svc.ledger.claim(1, "chat", now=svc.now())
    outcome = await svc.answers.answer(key, "chat")
    rows = [e.payload for channel, e in getattr(svc.bus, "published", []) if channel in (
        svc.settings.room_delivery_channel, svc.settings.room_skipped_channel)]
    last = rows[-1] if rows else {}
    return {**took, "outcome": outcome, "reason": last.get("skip_reason"),
            "gif_policy": (last.get("metadata") or {}).get("social_gif_policy")}


def exchange(svc: Any, payload: dict) -> dict:
    return asyncio.run(exchange_async(svc, payload))


def decided(bus: Any, channel: str = "orion:social:turn-policy") -> dict:
    """What the bridge decided about the last message, as it was published."""
    return [e.payload for c, e in bus.published if c == channel][-1]
