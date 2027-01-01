"""What the last turn of a chat touched, for the map reminder at the next turn's start.

The refs come from Orion's own tool calls (a pull request looked at, a file read, a pursuit named in a command), never from
message text: a message can quote a page or a stranger. A helper's calls do not count. Kept beside
``last_tool_fetch_cache.py``, whose note on two tabs sharing one session id holds here too.

Key: ``orion:harness:last_turn_refs:{session_id}``, a JSON list of refs, 24 hours. Each turn replaces the record, also with
nothing, because "the last turn" is one turn. Never raises.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from orion.core.bus.not_kept import nothing_is_kept
from orion.fcc.map_reminder_hook import extract_refs_from_tool_call
from orion.harness.reading_receipts import _content_blocks, _parent_tool_use_id

logger = logging.getLogger("orion.harness.last_turn_refs")

_KEY_PREFIX = "orion:harness:last_turn_refs"
TTL_SEC = 24 * 3600
MAX_REFS = 40
REDIS_WAIT_SEC = 2.0  # both calls sit in a chat turn's path, and the client's own timeout is 60 s


class TurnRefs:
    """Collects the refs of one turn from its step stream."""

    def __init__(self) -> None:
        self._refs: dict[str, None] = {}

    def observe(self, step: dict[str, Any]) -> None:
        if _parent_tool_use_id(step):
            return
        for block in _content_blocks(step):
            if block.get("type") != "tool_use" or not isinstance(block.get("input"), dict):
                continue
            for ref in extract_refs_from_tool_call(str(block.get("name") or ""), block["input"]):
                self._refs.pop(ref, None)  # touched again: it counts as the latest
                self._refs[ref] = None

    def refs(self) -> list[str]:
        """The latest MAX_REFS, oldest first."""
        return list(self._refs)[-MAX_REFS:]


async def publish_last_turn_refs(bus: Any, *, session_id: str | None, refs: list[str]) -> None:
    if not session_id or nothing_is_kept():
        return
    key = f"{_KEY_PREFIX}:{session_id}"
    try:
        if refs:
            await asyncio.wait_for(bus.redis.setex(key, TTL_SEC, json.dumps(refs)), REDIS_WAIT_SEC)
        else:
            await asyncio.wait_for(bus.redis.delete(key), REDIS_WAIT_SEC)
    except Exception:  # noqa: BLE001 -- the record is never worth a failed turn
        logger.warning("last_turn_refs_write_failed key=%s", key, exc_info=True)


async def read_last_turn_refs(bus: Any, *, session_id: str | None) -> list[str]:
    if not session_id:
        return []
    key = f"{_KEY_PREFIX}:{session_id}"
    try:
        raw = await asyncio.wait_for(bus.redis.get(key), REDIS_WAIT_SEC)
        parsed = json.loads(raw) if raw else []
    except Exception:  # noqa: BLE001 -- no record means no reminder
        logger.warning("last_turn_refs_read_failed key=%s", key, exc_info=True)
        return []
    return [r for r in parsed if isinstance(r, str) and r] if isinstance(parsed, list) else []
