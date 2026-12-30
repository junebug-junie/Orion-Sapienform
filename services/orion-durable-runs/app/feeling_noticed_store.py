"""One ``feeling_noticed`` row for each feeling change that won attention, kept up to date.

Design: docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md, "Build contract", step 6. Once each temporal self step:
Redis ``orion:feeling:won`` gives the win, and the files under <self>/feelings/offers/ (orion/fcc/feeling_hook.py) say which run
or chat met it and what Orion wrote. The row is written again only when it says something new.
"""
from __future__ import annotations

import asyncio
import json
import logging
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

from orion.fcc.feeling_hook import read_json, safe_id
from orion.feeling.attention import FEELING_WON_REDIS_KEY
from orion.feeling.baselines import utc
from orion.feeling.noticed import NOTICED_KIND, is_final, noticed_payload, parse_won
from orion.temporal_self.sources import feeling_noticed

logger = logging.getLogger("orion-durable-runs.feeling_noticed")

STATEMENT_TIMEOUT = "5s"
KEEP_FILES = timedelta(days=1)       # Orion can still put it in words this long
FILES = ("run.json", "chat.json", "held.json", "words.json")

# Rows whose win has left Redis and whose folder never came: nobody else would end their waiting.
WAITING_SQL = """
SELECT payload_json FROM temporal_self_event
 WHERE source_kind = 'feeling_noticed' AND payload_json->>'why_none' = 'waiting' AND occurred_at > %(since)s
"""
# A row a reader may have seen in a list (it had reached somebody) keeps the words it had in ``supersedes``, as the chronicle does.
# Any change moves ingested_at, so a reader that looks at what is new sees it.
UPSERT_SQL = """
INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref, correlation_id, subject_ref,
                                 related_refs, label, payload_json)
VALUES (%(event_id)s, %(day_id)s, %(occurred_at)s, 'feeling_noticed', 'feeling', %(source_ref)s, %(correlation_id)s,
        'orion:feeling', %(related_refs)s, %(label)s, %(payload)s::jsonb)
ON CONFLICT (event_id) DO UPDATE SET
  label = EXCLUDED.label, correlation_id = EXCLUDED.correlation_id, related_refs = EXCLUDED.related_refs, ingested_at = now(),
  payload_json = CASE WHEN jsonb_array_length(temporal_self_event.payload_json->'reached') = 0 THEN EXCLUDED.payload_json
    ELSE EXCLUDED.payload_json || jsonb_build_object('supersedes',
      COALESCE(temporal_self_event.payload_json->'supersedes', '[]'::jsonb) || jsonb_build_array(jsonb_build_object(
        'label', temporal_self_event.label, 'ingested_at', temporal_self_event.ingested_at))) END
  WHERE temporal_self_event.payload_json - 'supersedes' IS DISTINCT FROM EXCLUDED.payload_json
RETURNING event_id
"""


def noticed_row(payload: Mapping[str, Any], tz_name: str) -> Optional[dict[str, Any]]:
    """The row, worded by the adapter every reader uses. None: the win does not name a kind of change."""
    event_id, won_at = f"{NOTICED_KIND}:{payload['transition_id']}", won_time(payload)
    event = feeling_noticed({"event_id": event_id, "occurred_at": won_at, "payload_json": payload}, tz_name)
    if event is None:
        return None
    return {
        "event_id": event_id,
        "day_id": won_at.astimezone(ZoneInfo(tz_name)).date().isoformat(),
        "occurred_at": won_at,
        "source_ref": payload["transition_id"],
        "correlation_id": event.correlation_id,
        "related_refs": event.related_refs,
        "label": event.label,
        "payload": json.dumps(payload, ensure_ascii=False),
    }


def won_time(payload: Mapping[str, Any]) -> datetime:
    return utc(datetime.fromisoformat(str(payload["won_at"]).replace("Z", "+00:00")))


def read_offers(root: Path) -> list[tuple[Path, dict[str, Any], dict[str, dict[str, Any]]]]:
    """(folder, what won, its files) for every offer on disk. A folder that cannot be read is left for the next step."""
    out = []
    for folder in sorted((root / "offers").glob("[!.]*")):
        won = parse_won(read_json(folder / "offer.json"))
        if won is None or folder.name != safe_id(won["transition_id"]):
            logger.warning("feeling_offer_unreadable folder=%s", folder.name)
            continue
        files = {name: read_json(folder / name) for name in FILES if (folder / name).exists()}
        if (folder / "ended").exists():
            files["ended"] = {}
        out.append((folder, won, files))
    return out


class NoticedSync:
    """``step(now)`` never raises: a noticed feeling must not cost the chronology its step."""

    def __init__(self, pool_getter: Any, redis_getter: Any, tz_name: str, root: Path) -> None:
        self._pool, self._redis, self._tz, self._root = pool_getter, redis_getter, tz_name, root

    async def step(self, now: datetime) -> Optional[int]:
        """How many rows were new or changed, or None when it failed (the next step does it again)."""
        try:
            return await asyncio.wait_for(self._step(utc(now)), timeout=10.0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("feeling_noticed_sync_failed error=%s", type(exc).__name__, exc_info=True)
            return None

    async def _step(self, now: datetime) -> int:
        offers = await asyncio.to_thread(read_offers, self._root)
        wins = {won["transition_id"]: (won, files) for _, won, files in offers}
        raw = None
        try:
            raw = await asyncio.wait_for(self._redis().get(FEELING_WON_REDIS_KEY), timeout=2.0)
        except Exception:  # noqa: BLE001 -- the files and the stored rows still go on
            logger.warning("feeling_won_read_failed", exc_info=True)
        won = parse_won(raw)
        if won is not None:
            wins.setdefault(won["transition_id"], (won, {}))
        changed = 0
        async with self._pool().connection() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                rows = await (await conn.execute(WAITING_SQL, {"since": now - KEEP_FILES})).fetchall()
                for row in rows:
                    old = parse_won(row["payload_json"])
                    if old is not None:
                        wins.setdefault(old["transition_id"], (old, {}))
                payloads = {tid: noticed_payload(w, files, now) for tid, (w, files) in wins.items()}
                for tid, payload in payloads.items():
                    params = noticed_row(payload, self._tz)
                    if params is None:
                        logger.warning("feeling_noticed_no_kind transition_id=%s", tid)
                        continue
                    cur = await conn.execute(UPSERT_SQL, params)
                    changed += len(await cur.fetchall())
        # Stored, over, and a day old: the folder has nothing more to say.
        for folder, won, _ in offers:
            payload = payloads[won["transition_id"]]
            if is_final(payload, now) and now - won_time(payload) > KEEP_FILES:
                await asyncio.to_thread(shutil.rmtree, folder, True)
        return changed
