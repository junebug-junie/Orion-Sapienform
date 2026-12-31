"""One ``feeling_noticed`` row for each feeling change that won attention, kept up to date.

Design: docs/superpowers/specs/2026-12-30-noticing-a-feeling-design.md, "Build contract", step 6. Once each temporal self step:
Redis ``orion:feeling:won`` gives the win, and the files under <self>/feelings/offers/ (orion/fcc/feeling_hook.py) say which run
or chat met it and what Orion wrote. The row is written again only when it says something new.

Orion can take their words back (``dig take-back``, <self>/feelings/taken_back/): the row keeps them, gets ``withdrawn_at``, and its
label loses them. That works with noticing switched off too, because the rows and their readers stay.
"""
from __future__ import annotations

import asyncio
import json
import logging
import shutil
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping, Optional
from zoneinfo import ZoneInfo

from orion.fcc.feeling_hook import drop_said_again, safe_id, taken_back
from orion.feeling.attention import FEELING_WON_REDIS_KEY
from orion.feeling.baselines import utc
from orion.feeling.noticed import NOTICED_KIND, is_final, keep_known, noticed_payload, parse_won, with_take_back
from orion.temporal_self.sources import feeling_noticed

logger = logging.getLogger("orion-durable-runs.feeling_noticed")

STATEMENT_TIMEOUT = "5s"
KEEP_FILES = timedelta(days=1)       # Orion can still put it in words this long
FILES = ("run.json", "chat.json", "held.json", "words.json")
LEAVING, GONE = ".leaving-", ".gone-"    # a folder on its way out: no reader takes a dot-name for an offer

# Rows whose win has left Redis and whose folder never came: nobody else would end their waiting. Of any age, because this service
# may have been down or switched off for days.
WAITING_SQL = """
SELECT payload_json FROM temporal_self_event
 WHERE source_kind = 'feeling_noticed' AND payload_json->>'why_none' = 'waiting'
"""
# Words that were taken back after the offer's folder went.
TAKEN_SQL = """
SELECT payload_json FROM temporal_self_event
 WHERE event_id = ANY(%(ids)s) AND payload_json->>'withdrawn_at' IS NULL AND btrim(coalesce(payload_json->>'words', '')) <> ''
"""
# Locked, so what is known is read and written in one go.
STORED_SQL = "SELECT payload_json FROM temporal_self_event WHERE event_id = ANY(%(ids)s) FOR UPDATE"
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


@dataclass(frozen=True)
class Offer:
    folder: Path
    won: Optional[dict[str, Any]]       # None: offer.json could not be read
    files: dict[str, dict[str, Any]]
    whole: bool                         # False: a file is there and could not be read


def _read(path: Path) -> Optional[dict[str, Any]]:
    """None: no such file. {}: taken, and not written down yet. Raises when it is there and cannot be read."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    data = json.loads(raw) if raw else {}
    if not isinstance(data, dict):
        raise ValueError("not an object")
    return data


def read_offers(root: Path) -> list[Offer]:
    out = []
    for folder in sorted((root / "offers").glob("[!.]*")):
        files, unread = {}, []
        for name in ("offer.json", *FILES):
            try:
                data = _read(folder / name)
            except (OSError, ValueError):
                unread.append(name)
                continue
            if data is not None:
                files[name] = data
        won = parse_won(files.pop("offer.json", None))
        if won is None or folder.name != safe_id(won["transition_id"]):
            won = None
            unread.append("offer.json")
        if unread:
            logger.warning("feeling_offer_unreadable folder=%s files=%s", folder.name, ",".join(dict.fromkeys(unread)))
        if (folder / "ended").exists():
            files["ended"] = {}
        out.append(Offer(folder, won, files, not unread))
    return out


def remove_folder(folder: Path, words: Optional[Mapping[str, Any]]) -> bool:
    """``words``: words.json as it was stored. The first rename ends all writing in the folder, so what Orion wrote since then is seen,
    and the folder stays for the next step. The second one says that it may go: a stop halfway never leaves a part to be read."""
    leaving = folder.with_name(LEAVING + folder.name)
    folder.rename(leaving)
    try:
        same = _read(leaving / "words.json") == words
    except (OSError, ValueError):
        same = False
    if not same:
        leaving.rename(folder)
        return False
    gone = folder.with_name(GONE + folder.name)
    shutil.rmtree(gone, ignore_errors=True)
    leaving.rename(gone)
    shutil.rmtree(gone, ignore_errors=True)
    return True


def finish_removals(root: Path) -> None:
    """What a stop left behind: a folder that was only leaving comes back, one that was let go is removed."""
    for folder in (root / "offers").glob(f"{LEAVING}*"):
        with suppress(OSError):
            folder.rename(folder.with_name(folder.name.removeprefix(LEAVING)))
    for folder in (root / "offers").glob(f"{GONE}*"):
        shutil.rmtree(folder, ignore_errors=True)


class NoticedSync:
    """``step(now)`` never raises: a noticed feeling must not cost the chronology its step."""

    def __init__(self, pool_getter: Any, redis_getter: Any, tz_name: str, root: Path, *, noticing: bool = True) -> None:
        """``noticing=False`` (FEELING_NOTICED_ENABLED): no win and no offer is read, only what Orion took back."""
        self._pool, self._redis, self._tz, self._root, self._noticing = pool_getter, redis_getter, tz_name, root, noticing

    async def step(self, now: datetime) -> Optional[int]:
        """How many rows were new or changed, or None when it failed (the next step does it again)."""
        try:
            return await asyncio.wait_for(self._step(utc(now)), timeout=10.0)
        except Exception as exc:  # noqa: BLE001
            logger.warning("feeling_noticed_sync_failed error=%s", type(exc).__name__, exc_info=True)
            return None

    async def _step(self, now: datetime) -> int:
        kept_folders = await asyncio.to_thread(drop_said_again, self._root)
        if kept_folders:
            logger.warning("feeling_take_back_not_removed folders=%s", ",".join(sorted(kept_folders)))
        taken, unread = await asyncio.to_thread(taken_back, self._root)
        if unread:
            logger.warning("feeling_take_back_unreadable files=%s", ",".join(unread))
        if not self._noticing and not taken:
            return 0
        offers: list[Offer] = []
        if self._noticing:
            await asyncio.to_thread(finish_removals, self._root)
            offers = await asyncio.to_thread(read_offers, self._root)
        # A folder that is only half read says nothing this time: what it does not say could be read as "it never happened".
        # After a day the rest of it is told. Such a folder is never removed.
        unsure = {o.folder.name for o in offers if not o.whole}
        wins = {o.won["transition_id"]: (o.won, o.files) for o in offers if o.won is not None}
        raw = None
        try:
            if self._noticing:
                raw = await asyncio.wait_for(self._redis().get(FEELING_WON_REDIS_KEY), timeout=2.0)
        except Exception:  # noqa: BLE001 -- the files and the stored rows still go on
            logger.warning("feeling_won_read_failed", exc_info=True)
        won = parse_won(raw)
        if won is not None:
            wins.setdefault(won["transition_id"], (won, {}))
        changed, stored = 0, {}
        async with self._pool().connection() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                rows = await (await conn.execute(WAITING_SQL)).fetchall() if self._noticing else []
                if gone := [f"{NOTICED_KIND}:{tid}" for tid in taken if tid not in wins]:
                    rows += await (await conn.execute(TAKEN_SQL, {"ids": gone})).fetchall()
                for row in rows:
                    old = parse_won(row["payload_json"])
                    if old is not None:
                        wins.setdefault(old["transition_id"], (old, {}))
                wins = {tid: win for tid, win in wins.items()
                        if safe_id(tid) not in unsure or now - won_time(win[0]) > KEEP_FILES}
                ids = [f"{NOTICED_KIND}:{tid}" for tid in wins]
                known = {row["payload_json"].get("transition_id"): row["payload_json"]
                         for row in await (await conn.execute(STORED_SQL, {"ids": ids})).fetchall()}
                for tid, (win, files) in wins.items():
                    try:
                        before = known.get(tid) or {}
                        payload = with_take_back(keep_known(before, noticed_payload(win, files, now)), before, taken.get(tid),
                                                 files.get("words.json") or {})
                        params = noticed_row(payload, self._tz)
                        if params is None:
                            logger.warning("feeling_noticed_no_kind transition_id=%s", tid)
                        else:
                            async with conn.transaction():  # a savepoint: one row that cannot be stored costs no other row
                                cur = await conn.execute(UPSERT_SQL, params)
                                changed += len(await cur.fetchall())
                        stored[tid] = payload
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("feeling_noticed_row_failed transition_id=%s error=%s", tid, type(exc).__name__)
        # Stored, over, and a day old: the folder has nothing more to say.
        for offer in offers:
            payload = stored.get(offer.won["transition_id"]) if offer.whole and offer.won is not None else None
            if payload is not None and offer.folder.name not in kept_folders and is_final(payload, now) and now - won_time(payload) > KEEP_FILES:
                await asyncio.to_thread(remove_folder, offer.folder, offer.files.get("words.json"))
        return changed
