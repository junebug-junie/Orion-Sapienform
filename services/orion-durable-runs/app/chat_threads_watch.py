"""Is somebody still sorting Juniper's chat into threads, and does Orion still get to see them?

Design: docs/superpowers/specs/2026-12-24-conversation-threads-design.md, section 4. This service is neither the keeper
(orion-memory-consolidation) nor the prompt builder (the Hub and the governor), so it can say that they stopped. What counts as an outage is
``orion/memory/threads/outage.py``. It looks once at start and then every 15 minutes.

* The messages come from ``chat_history_log`` and ``chat_turn_path``, never from the keeper's own rows.
* One ``chat_thread_outage`` row is open at a time, in all processes (a unique index). It closes when two looks in a row found nothing wrong,
  or found the same other reason. The other reason then gets a row, and a notice, of its own: "it goes on by itself when the machines are cool"
  must not stay the last word when the keeper has died. The count is in the row, so a restart does not lose it.
* Juniper gets one notice for each outage. It is sent again on later looks until orion-notify takes it, and when it is over she gets one line.
* ``GET /chat-threads/outage`` is how orion-mind hears of it: only that service changes Prime's state. A look that failed is a 503, never "no
  outage".
* A lost block is one that the Hub said it sent (``chat_threads_hub``: sent) in each of the last six runs. So the order of a deploy, a Hub or
  governor that was rolled back, and a switch that is off in the Hub alone raise no alarm, and end one. /health says so (``hub_offers``: false).
* A message counts only when it was said after the first look with that part switched on (Redis, ``WATCH_KEY``). So the days before the first
  deploy raise no alarm, and a keeper that was never woken is found 2 hours after the first message. If the key is lost, the count starts again.

* It is also the reader of ``thread_sentences_lost``: how often a repair took a true sentence about earlier talk out of a reply. That is
  no outage, so it has no row. Three new ones among her newest 60 answered messages send Juniper one notice, and at most one a week. Nothing switches off by itself.

Nothing here holds, logs or sends words from a chat.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from fastapi import APIRouter, HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from orion.memory.threads.outage import KeepRow, MessageProof, Outage, Receipt, Watch, judge, lost_for_good, works_again
from orion.memory.threads.source import SOURCES_SQL, TZ, is_juniper_chat
from orion.schemas.chat_thread import ThreadOutageV1
from orion.schemas.notify import NotificationRequest

logger = logging.getLogger("orion-durable-runs.chat_threads_watch")

LOOK_SEC = 900.0
RETRY_SEC = 60.0                      # after a look that failed
STALE = timedelta(seconds=2 * LOOK_SEC + 300)
LOOK_BACK = timedelta(days=14)        # longer than the keeper's 72 hours, so a quiet weekend does not hide the last six answers
RECEIPTS_OF = 60                      # the newest answered messages whose runs are read: six that count are among them
HUB_SAID_OF = 20                      # the newest of them, for /health
TRIES = 3                             # the keeper's: after that a turn stays failed, and is finished
GOOD_LOOKS = 2
RECENT = timedelta(hours=48)
WATCH_KEY = "orion:chat_threads:watched_from"
EVENT_KIND = "chat_threads_outage"
LOST_KIND = "chat_threads_sentences_lost"
LOST_AT_MOST = 2                      # of the newest 60: Orion's own number is one in 20
LOST_AGAIN = timedelta(days=7)
LOST_TOLD_KEY = "orion:chat_threads:sentences_lost_told_at"

# That column is UTC with no zone. A row with no id is one the keeper never reads, so it must not count here.
MESSAGES_SQL = SOURCES_SQL + " WHERE created_at >= %(since)s AND correlation_id IS NOT NULL"
# A durable message whose reply was never saved has no chat row. The run's brief says where it came from, as the saved row would have.
UNSAVED_SQL = """
SELECT p.chat_correlation_id AS correlation_id, coalesce(r.request -> 'brief' ->> 'chat_history_source', 'hub_orion') AS source, p.session_id,
       r.request -> 'brief' ->> 'turn_origin' AS turn_origin, r.request -> 'brief' -> 'client_meta' AS client_meta, p.claimed_at AS created_at,
       true AS has_prompt, coalesce(p.shown_text, '') <> '' AS has_reply
FROM chat_turn_path p LEFT JOIN durable_admission_runs r ON r.run_id = 'chat-' || p.chat_correlation_id
WHERE p.claimed_at >= %(since)s AND coalesce(btrim(p.message), '') <> ''
  AND NOT EXISTS (SELECT 1 FROM chat_history_log h WHERE h.correlation_id = p.chat_correlation_id)
"""
# A record made when a saved reply is handed back (orion/hub/durable_chat_reply.py) comes from no governor, so it proves nothing.
RECEIPTS_SQL = """
SELECT coalesce(chat_correlation_id, correlation_id) AS turn_id, run_artifact ->> 'chat_threads_hub' AS hub,
       run_artifact ->> 'chat_threads_sha256' AS sha256, run_artifact ->> 'chat_threads_health' AS health,
       coalesce(run_artifact -> 'reflection' ->> 'thread_sentences_lost', '0') AS lost
FROM harness_turn_trace
WHERE (chat_correlation_id = ANY(%(ids)s) OR (chat_correlation_id IS NULL AND correlation_id = ANY(%(ids)s))) AND run_artifact IS NOT NULL
  AND coalesce(run_artifact ->> 'compliance_verdict', '') NOT IN ('failed', 'refused')
  AND coalesce(run_artifact ->> 'grounding_status', '') <> 'attempt_record_missing'
"""
KEEP_SQL = f"""
SELECT turn_id, max(finished_at) FILTER (WHERE outcome IN ('kept', 'nothing') OR (outcome = 'failed' AND attempts >= {TRIES})) AS finished_at,
       (array_agg(outcome ORDER BY read_no DESC))[1] = 'missed' AS missed,
       max(asked_at) FILTER (WHERE outcome = 'waiting') AS refused_at
FROM chat_thread_keep WHERE turn_id = ANY(%(ids)s) GROUP BY turn_id
"""

COLUMNS = ", ".join(ThreadOutageV1.model_fields)
OPEN_SQL = f"SELECT {COLUMNS} FROM chat_thread_outage WHERE closed_at IS NULL"
CLOSED_SQL = f"SELECT {COLUMNS} FROM chat_thread_outage WHERE closed_at > %(since)s ORDER BY closed_at DESC"
# Two processes that look at once: the second insert finds the first one's row, and does nothing.
START_SQL = """
INSERT INTO chat_thread_outage (outage_id, reason, started_at, detail) VALUES (%(id)s, %(reason)s, %(now)s, %(detail)s) ON CONFLICT DO NOTHING
"""
DETAIL_SQL = "UPDATE chat_thread_outage SET detail = %(detail)s, closed_at = %(closed_at)s WHERE outage_id = %(id)s"
# The row stays locked while its notice is sent, so another process sends none.
TO_TELL_SQL = OPEN_SQL + " AND notified_at IS NULL FOR UPDATE SKIP LOCKED"
TOLD_SQL = """
UPDATE chat_thread_outage SET notify_tries = notify_tries + 1, notice_id = coalesce(%(notice_id)s, notice_id),
       notified_at = CASE WHEN %(notice_id)s::text IS NOT NULL THEN %(now)s::timestamptz END WHERE outage_id = %(id)s
"""
OVER_SQL = CLOSED_SQL.replace("ORDER BY", "AND notified_at IS NOT NULL AND recovery_notified_at IS NULL ORDER BY") + " FOR UPDATE SKIP LOCKED"
TOLD_OVER_SQL = "UPDATE chat_thread_outage SET recovery_notified_at = %(now)s WHERE outage_id = %(id)s"

Send = Callable[[NotificationRequest], Awaitable[Optional[str]]]      # the notice's id when orion-notify took it, else None

_STOPPED = {
    "no_receipt": "Orion's chat prompt no longer holds their list of conversation threads",
    "block_unread": "Orion's chat prompt says that the conversation threads could not be read",
    "not_kept": "New chat messages are no longer sorted into conversation threads",
    "too_hot": "New chat messages have waited 12 hours to be sorted into conversation threads, because the machines were too hot",
}
_DO = {
    "no_receipt": "Look at the logs of orion-hub and orion-harness-governor. CHAT_THREADS_BLOCK_ENABLED turns the list off.",
    "block_unread": "Look at the log of orion-hub: it reads the threads from Postgres.",
    "not_kept": "Look at the log of orion-memory-consolidation. CHAT_THREADS_KEEP_ENABLED turns the sorting off.",
    "too_hot": "Nothing is broken. It goes on by itself when the machines are cool enough.",
}
_OVER = {
    "works_again": "Conversation threads work again",
    "switched_off": "Conversation threads were switched off, so the check has stopped looking",
    "not_offered": "The Hub no longer gives Orion the list: it is switched off there, or the Hub was rolled back. So nobody knows whether it works",
    "became_other": "That problem with conversation threads is over, and another one has taken its place. It has a message of its own",
    "not_seen": "The check finds nothing wrong with conversation threads now, but it has seen nothing go right yet either",
}


def _utc(at: datetime) -> datetime:
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


def notice(outage: ThreadOutageV1, *, source: str) -> NotificationRequest:
    """What Juniper reads, in the app and by email. The id is the outage's own, so a second send of it is the same notice."""
    since = datetime.fromisoformat(outage.detail["first_said_at"]).astimezone(TZ) if outage.detail.get("first_said_at") else outage.started_at.astimezone(TZ)
    n = int(outage.detail.get("messages") or 0)
    return NotificationRequest(
        notification_id=uuid5(outage.outage_id, "stopped"), source_service=source, event_kind=EVENT_KIND, severity="error", title="Conversation threads have stopped",
        body_text=(f"{_STOPPED[outage.reason]}. Since {since:%Y-%m-%d %H:%M} Denver time, {n} message{'' if n == 1 else 's'} so far. "
                   f"Orion still has the recent turns of each chat, and the chats themselves are not touched. {_DO[outage.reason]}"),
        tags=["memory", "chat_threads"], channels_requested=["in_app", "email"], dedupe_key=f"{EVENT_KIND}:{outage.outage_id}", dedupe_window_seconds=86400)


def lost_notice(lost: int, shown: int, now: datetime, *, source: str) -> NotificationRequest:
    return NotificationRequest(
        notification_id=uuid5(NAMESPACE_URL, f"{LOST_KIND}:{now.date()}"), source_service=source, event_kind=LOST_KIND, severity="warning",
        title="Conversation threads: replies lose sentences about earlier talk",
        body_text=(f"In at least {lost} of the last {shown} replies where Orion saw their list of threads, the last check took out a sentence about earlier talk "
                   "that a thread backs. The real number can be higher: a sentence in other words than the thread is not counted. The count can also not tell a "
                   "true sentence from a false one that sounds like it. Orion can say which sentences they were: they are on the record of each turn. Recommendation: set CHAT_THREADS_BLOCK_ENABLED "
                   "to false on orion-hub and orion-durable-runs until the wording of that check is fixed. Nothing was switched off."),
        tags=["memory", "chat_threads"], channels_requested=["in_app", "email"], dedupe_key=LOST_KIND, dedupe_window_seconds=86400)


def over_notice(outage: ThreadOutageV1, *, source: str) -> NotificationRequest:
    lost = int(outage.detail.get("never_read") or 0)
    gone = f" {lost} message{' was' if lost == 1 else 's were'} never read, or only half of it." if lost else ""
    return NotificationRequest(
        notification_id=uuid5(outage.outage_id, "over"), source_service=source, event_kind=EVENT_KIND, severity="info", title="Conversation threads: the outage is over",
        body_text=f"{_OVER.get(str(outage.detail.get('ended')), _OVER['not_seen'])}. It began {outage.started_at.astimezone(TZ):%Y-%m-%d %H:%M} Denver time.{gone}",
        tags=["memory", "chat_threads"], channels_requested=["in_app"], dedupe_key=f"{EVENT_KIND}:{outage.outage_id}:over", dedupe_window_seconds=86400)


def notify_sender(settings: Any) -> Send:
    async def send(request: NotificationRequest) -> Optional[str]:
        from orion.notify.client import NotifyClient

        url = (settings.hecate_session_notify_url or "").strip()
        if not url:
            return None
        client = NotifyClient(url, api_token=(settings.hecate_session_notify_api_token or "").strip() or None)
        sent = await asyncio.to_thread(client.send, request)
        return str(sent.notification_id or request.notification_id) if sent.ok else None

    return send


class ChatThreadsWatch:
    def __init__(self, *, pool: Any, redis_getter: Callable[[], Any], send: Send, keep_on: bool, block_on: bool, source: str = "orion-durable-runs",
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.pool, self.redis_getter, self.send, self.now, self.source = pool, redis_getter, send, now, source
        self.on = {"keep": keep_on, "block": block_on}
        self.checked_at: Optional[datetime] = None
        self.hub_offers: Optional[bool] = None
        self.hub_said: dict[str, int] = {}
        # Of the newest 60 answered, the replies made with the block: when each was asked for, and whether it lost a sentence about earlier talk.
        self.replies: list[tuple[datetime, bool]] = []
        self.last_error: Optional[str] = None      # of the last look. The type only: a database error can quote a row

    async def _rows(self, conn: Any, sql: str, args: Optional[Mapping[str, Any]] = None) -> list[dict[str, Any]]:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(sql, args or {})
            return list(await cur.fetchall()) if cur.description else []

    async def _watch(self, now: datetime) -> Watch:
        redis = self.redis_getter()
        raw = await redis.get(WATCH_KEY)
        saved = json.loads(raw) if raw else {}
        kept = {part: saved.get(part) or now.isoformat() for part, on in self.on.items() if on}
        if kept != saved:
            await redis.set(WATCH_KEY, json.dumps(kept))
        start = {f"{part}_from": datetime.fromisoformat(at) for part, at in kept.items()}
        return Watch(keep=self.on["keep"], block=self.on["block"], **start)

    async def _messages(self, conn: Any, now: datetime, watch: Watch) -> list[MessageProof]:
        since = now - LOOK_BACK
        rows = {str(r["correlation_id"]): r for r in [
            *await self._rows(conn, UNSAVED_SQL, {"since": since}), *await self._rows(conn, MESSAGES_SQL, {"since": since.astimezone(timezone.utc).replace(tzinfo=None)})]}
        hers = {i: r for i, r in rows.items() if (r["has_prompt"] or r["has_reply"]) and is_juniper_chat(r)}
        said = {i: _utc(r["created_at"]) for i, r in hers.items()}
        keeps = {r["turn_id"]: KeepRow(finished_at=r["finished_at"], refused_at=r["refused_at"], missed=bool(r["missed"])) for r in await self._rows(conn, KEEP_SQL, {"ids": list(hers)})}
        answered = sorted((i for i, r in hers.items() if r["has_prompt"] and r["has_reply"]), key=said.__getitem__)[-RECEIPTS_OF:]
        receipts: dict[str, list[Receipt]] = {}
        shown, lost = set(), set()
        for r in await self._rows(conn, RECEIPTS_SQL, {"ids": answered}):
            receipts.setdefault(r["turn_id"], []).append(Receipt(r["sha256"], r["health"], r["hub"]))
            if watch.block and r["sha256"] is not None and said[r["turn_id"]] >= watch.block_from:
                shown.add(r["turn_id"])
                if r["lost"].isdigit() and int(r["lost"]):
                    lost.add(r["turn_id"])
        self.replies = [(said[i], i in lost) for i in shown]
        # What the Hub said of the newest that it did not take for somebody else's. False: the Hub or the governor predates the threads, was
        # rolled back, or has them off. All of these are hers by the saved row, so many "not_hers" are a fault that raises no outage: /health has them.
        said_of = [next((h for h in ("sent", "off", "not_hers") if h in {r.hub for r in receipts[i]}), "nothing") for i in reversed(answered) if i in receipts]
        self.hub_offers = next((h == "sent" for h in said_of if h != "not_hers"), None)
        self.hub_said = dict(Counter(said_of[:HUB_SAID_OF]))
        return [MessageProof(i, said[i], bool(r["has_reply"]), receipts.get(i, ()), keeps.get(i), bool(r["has_prompt"])) for i, r in hers.items()]

    async def look(self) -> Optional[Outage]:
        """One check, whole or not at all: a failure leaves the row and ``checked_at`` as they were."""
        try:
            now = self.now()
            watch = await self._watch(now)
            async with self.pool.connection() as conn:
                messages = await self._messages(conn, now, watch)
                found = judge(messages, now, watch)
                async with conn.transaction():
                    await self._store(conn, found, messages, now)
        except Exception as exc:
            self.last_error = type(exc).__name__
            raise
        self.checked_at, self.last_error = now, None
        try:
            await self._tell(now)
        except Exception as exc:  # noqa: BLE001 -- the check itself is good. The notice is tried again on the next look
            logger.error("chat_threads_notice_failed err=%s", type(exc).__name__)
        try:
            await self._tell_lost(now, watch)
        except Exception as exc:  # noqa: BLE001 -- the same
            logger.error("chat_threads_lost_notice_failed err=%s", type(exc).__name__)
        return found

    async def _tell_lost(self, now: datetime, watch: Watch) -> None:
        if not watch.block:
            return
        redis = self.redis_getter()
        raw = await redis.get(LOST_TOLD_KEY)
        told = datetime.fromisoformat(raw.decode() if isinstance(raw, bytes) else raw) if raw else None
        # One from before the block was last switched on was about another wording.
        if told is not None and told >= watch.block_from:
            if now - told < LOST_AGAIN:
                return
        else:
            told = watch.block_from
        # Only what is new since then: the same three replies are not news twice.
        new = [lost for at, lost in self.replies if at > told]
        lost, shown = sum(new), len(new)
        if lost <= LOST_AT_MOST:
            return
        logger.warning("chat_threads_sentences_lost lost=%d shown=%d", lost, shown)
        if await self._sent(lost_notice(lost, shown, now, source=self.source)):
            await redis.set(LOST_TOLD_KEY, now.isoformat())

    async def _store(self, conn: Any, found: Optional[Outage], messages: list[MessageProof], now: datetime) -> None:
        rows = await self._rows(conn, OPEN_SQL + " FOR UPDATE")
        if not rows:
            if found is not None:
                await self._open(conn, found, now)
            return
        outage = ThreadOutageV1.model_validate(rows[0])
        detail, closed_at = dict(outage.detail), None
        if found is not None:
            detail["good_looks"] = 0
            other = detail.pop("other", None) or {}
            if found.reason == outage.reason:
                detail["messages"] = found.messages
            else:
                looks = int(other.get("looks") or 0) + 1 if other.get("reason") == found.reason else 1
                detail["other"] = {"reason": found.reason, "looks": looks}
                if looks >= GOOD_LOOKS:      # another problem now. What Juniper and Prime were told no longer says what is wrong
                    closed_at, detail["ended"] = now, "became_other"
        else:
            detail.pop("other", None)
            detail["good_looks"] = int(detail.get("good_looks") or 0) + 1
            if detail["good_looks"] >= GOOD_LOOKS:
                closed_at = now
                part = "keep" if outage.reason in ("not_kept", "too_hot") else "block"
                detail["ended"] = ("switched_off" if not self.on[part] else
                                   "works_again" if works_again(outage.reason, messages, outage.started_at) else
                                   "not_offered" if part == "block" and self.hub_offers is False else "not_seen")
        if closed_at is not None and outage.reason in ("not_kept", "too_hot"):
            detail["never_read"] = lost_for_good(messages, datetime.fromisoformat(detail["first_said_at"]) if detail.get("first_said_at") else outage.started_at)
        await self._rows(conn, DETAIL_SQL, {"id": outage.outage_id, "detail": Jsonb(detail), "closed_at": closed_at})
        if closed_at is not None:
            logger.info("chat_threads_outage_closed id=%s reason=%s ended=%s", outage.outage_id, outage.reason, detail["ended"])
            if found is not None:
                await self._open(conn, found, now)

    async def _open(self, conn: Any, found: Outage, now: datetime) -> None:
        await self._rows(conn, START_SQL, {"id": uuid4(), "reason": found.reason, "now": now, "detail": Jsonb(
            {"messages": found.messages, "first_said_at": found.first_said_at.isoformat(), "good_looks": 0})})
        logger.error("chat_threads_outage_found reason=%s messages=%d", found.reason, found.messages)

    async def _tell(self, now: datetime) -> None:
        async with self.pool.connection() as conn:
            async with conn.transaction():
                for row in await self._rows(conn, TO_TELL_SQL):
                    outage = ThreadOutageV1.model_validate(row)
                    notice_id = await self._sent(notice(outage, source=self.source))
                    await self._rows(conn, TOLD_SQL, {"id": outage.outage_id, "notice_id": notice_id, "now": now})
            async with conn.transaction():
                for row in await self._rows(conn, OVER_SQL, {"since": now - RECENT}):
                    outage = ThreadOutageV1.model_validate(row)
                    if await self._sent(over_notice(outage, source=self.source)):
                        await self._rows(conn, TOLD_OVER_SQL, {"id": outage.outage_id, "now": now})

    async def _sent(self, request: NotificationRequest) -> Optional[str]:
        try:
            notice_id = await self.send(request)
        except Exception as exc:  # noqa: BLE001
            logger.warning("chat_threads_notice_not_sent err=%s", type(exc).__name__)
            return None
        if notice_id is None:
            logger.warning("chat_threads_notice_refused key=%s", request.dedupe_key)
        return notice_id

    async def report(self) -> dict[str, Any]:
        """What orion-mind reads. Raises when the last look is not good enough to say anything."""
        now = self.now()
        if self.last_error is not None or self.checked_at is None or now - self.checked_at > STALE:
            raise RuntimeError(f"the last check failed ({self.last_error})" if self.last_error else "no fresh check")
        async with self.pool.connection() as conn:
            still = [ThreadOutageV1.model_validate(r).model_dump(mode="json") for r in await self._rows(conn, OPEN_SQL)]
            closed = [ThreadOutageV1.model_validate(r).model_dump(mode="json") for r in await self._rows(conn, CLOSED_SQL, {"since": now - RECENT})]
        return {"checked_at": self.checked_at.isoformat(), "open": still[0] if still else None, "recently_closed": closed}

    async def run_forever(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            wait = LOOK_SEC
            try:
                await self.look()
            except Exception as exc:  # noqa: BLE001 -- said in /health and by the 503. It looks again soon
                logger.error("chat_threads_look_failed err=%s", type(exc).__name__)
                wait = RETRY_SEC
            try:
                await asyncio.wait_for(stop.wait(), timeout=wait)
            except asyncio.TimeoutError:
                pass

    def health(self) -> dict[str, Any]:
        return {"checked_at": self.checked_at.isoformat() if self.checked_at else None, "last_error": self.last_error, "on": self.on, "hub_offers": self.hub_offers,
                "hub_said": self.hub_said, "sentences": {"shown": len(self.replies), "lost": sum(lost for _, lost in self.replies)}}


def build_chat_threads_router(watch_of: Callable[[], Optional[ChatThreadsWatch]]) -> APIRouter:
    router = APIRouter(prefix="/chat-threads")

    @router.get("/outage")
    async def read_outage() -> dict[str, Any]:
        watch = watch_of()
        if watch is None:
            raise HTTPException(503, "the check of conversation threads is not running (durable runs admission)")
        try:
            return await watch.report()
        except Exception as exc:  # noqa: BLE001 -- unknown is not "no outage"
            raise HTTPException(503, f"not known: {exc if isinstance(exc, RuntimeError) else type(exc).__name__}") from exc

    return router


__all__ = ["ChatThreadsWatch", "WATCH_KEY", "build_chat_threads_router", "notice", "notify_sender", "over_notice"]
