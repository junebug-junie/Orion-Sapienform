"""Other people's words that Juniper brings into a chat message: from Hub's page to the turn's client_meta.

The rule and the stored shape are orion/schemas/carried.py. The page sends ``carried`` beside her text; the turn reads and stores
it from client_meta, on both chat lanes and on every retry. A client cannot set client_meta itself.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

import httpx

from orion.schemas.carried import CARRIED_KEY, carried_from_page

SWITCHED_OFF = "Bringing other people's words is switched off in Hub. Nothing was sent to Orion."
ONLY_TO_ORION = "Only a message to Orion can bring other people's words. Choose Orion or Agent mode, then send it again."

GOVERNOR_NOT_READY = ("Orion cannot tell your line from other people's words yet: orion-harness-governor is older than Hub, or does "
                      "not answer. Nothing was sent to Orion.")
HEALTH_TIMEOUT_SEC = 2.0


async def governor_reads_them(settings: Any) -> bool:
    """Does the running governor say it can tell her line from the thread? No answer is no."""
    try:
        async with httpx.AsyncClient(timeout=HEALTH_TIMEOUT_SEC) as client:
            resp = await client.get(settings.HARNESS_GOVERNOR_HEALTH_URL.strip().rstrip("/") + "/health")
        return resp.status_code == 200 and resp.json().get("carried_words") is True
    except Exception:  # noqa: BLE001 -- unknown is no
        return False


async def can_bring(settings: Any) -> bool:
    """Does the page show its button? With the switch off nothing is asked."""
    return bool(settings.HUB_CARRIED_WORDS_ENABLED) and await governor_reads_them(settings)


async def bring(data: Mapping[str, Any], own_words: str, *, settings: Any, to_orion: bool) -> Dict[str, Any]:
    """``carried_meta``, and the governor asked again: it can have been put back since the page got its button."""
    meta = carried_meta(data, own_words, enabled=settings.HUB_CARRIED_WORDS_ENABLED, to_orion=to_orion)
    if meta and not await governor_reads_them(settings):
        raise ValueError(GOVERNOR_NOT_READY)
    return meta


def carried_meta(data: Mapping[str, Any], own_words: str, *, enabled: bool, to_orion: bool) -> Dict[str, Any]:
    """What to add to the turn's client_meta. Empty for an ordinary message. ValueError, in words for her, when the parts cannot
    be kept: a message is refused whole, never sent on without the words she brought."""
    raw = data.get(CARRIED_KEY)
    if raw is None:
        return {}
    if not enabled:
        raise ValueError(SWITCHED_OFF)
    if not to_orion:
        raise ValueError(ONLY_TO_ORION)
    bundle = carried_from_page(raw, own_words=own_words)
    return {CARRIED_KEY: bundle.model_dump(mode="json")} if bundle else {}
