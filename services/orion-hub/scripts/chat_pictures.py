"""Which of Orion's pictures a chat message shows Juniper (spec 2026-11-29, items 8 and 9).

A message about a daydream carries ``client_meta.attachments``:
``[{"origin": "daydream", "sha256": ..., "caption": ...}]``. The browser builds the image URL
from the hash (``/api/reverie/visual/image/{sha256}``, the permanent reverie store). No URL is
stored and none comes from model text.

The tray finds the row by ``client_meta.message_id``. Its ``correlation_id`` cannot do it: orion-notify's
persistence envelope gets a new one, so it never equals the chat row's (0 of 439 live rows, 2026-12-22).
Hub's database role cannot read ``chat_message``, the only other table with both ids.

``client_meta.attach`` is a different record: whether *Orion* was shown the picture on that turn.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger("orion-hub.chat_pictures")

ORIGIN = "daydream"
_SHA = re.compile(r"^[0-9a-f]{64}$")

_META_SQL = """
SELECT client_meta->>'message_id' AS message_id, client_meta
FROM chat_history_log
WHERE client_meta->>'message_id' = ANY(:ids)
"""


def daydream_picture(sha256: Any, caption: Any = "") -> Optional[Dict[str, str]]:
    """The one display record, or None when there is no usable hash."""
    sha = str(sha256 or "").strip().lower()
    if not _SHA.match(sha):
        return None
    return {"origin": ORIGIN, "sha256": sha, "caption": str(caption or "").strip()}


def pictures_from_meta(meta: Any) -> List[Dict[str, str]]:
    """The daydream pictures one stored ``client_meta`` names. Anything else is ignored."""
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except ValueError:
            return []
    if not isinstance(meta, dict):
        return []
    found = []
    items = meta.get("attachments")
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("origin") == ORIGIN:
            picture = daydream_picture(item.get("sha256"), item.get("caption"))
            if picture:
                found.append(picture)
    return found


def _fetch_meta(ids: Sequence[str]) -> List[Dict[str, Any]]:
    from scripts.pg_engine import get_engine
    from sqlalchemy import text

    engine = get_engine()
    if engine is None:
        return []
    with engine.connect() as conn:
        conn.execute(text("SET LOCAL statement_timeout = 3000"))  # a slow read must not hold the tray
        return [dict(r) for r in conn.execute(text(_META_SQL), {"ids": list(ids)}).mappings()]


def add_pictures(messages: Any, *, fetch: Optional[Callable[[Sequence[str]], List[Dict[str, Any]]]] = None) -> Any:
    """Put ``attachments`` on the tray's messages. A failed lookup leaves the messages as they were."""
    if not isinstance(messages, list):
        return messages
    ids = sorted({str(m["message_id"]) for m in messages if isinstance(m, dict) and m.get("message_id")})
    if not ids:
        return messages
    try:
        rows = (fetch or _fetch_meta)(ids)
    except Exception as exc:  # noqa: BLE001 -- the message matters more than its picture
        logger.warning("chat_pictures_lookup_failed messages=%d err=%s", len(ids), exc)
        return messages
    by_id = {str(r.get("message_id")): pictures_from_meta(r.get("client_meta")) for r in rows}
    return [
        {**m, "attachments": by_id[str(m.get("message_id"))]}
        if isinstance(m, dict) and by_id.get(str(m.get("message_id"))) else m
        for m in messages
    ]
