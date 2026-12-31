"""Other people's words that Juniper brings into a chat message: from Hub's page to the turn's client_meta.

The rule and the stored shape are orion/schemas/carried.py. The page sends ``carried`` beside her text; the turn reads and stores
it from client_meta, on both chat lanes and on every retry. A client cannot set client_meta itself.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

from orion.schemas.carried import CARRIED_KEY, carried_from_page

SWITCHED_OFF = "Bringing other people's words is switched off in Hub. Nothing was sent to Orion."
ONLY_TO_ORION = "Only a message to Orion can bring other people's words. Choose Orion or Agent mode, then send it again."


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
