"""Two workers that answer Orion's owed threads, and everything between a finished turn and the room.

Design: docs/superpowers/specs/2026-12-31-callsyne-threads-design.md. The chat worker claims a few threads and answers them
one after another. The deep worker takes one waiting thread at a time, and only while the chat worker is busy. Nothing is
answered until the ledger has been rebuilt from ``external_room_messages``: without that, a restart would answer twice.

Hub decides what may be posted (``outgoing``). This posts ``outgoing.text`` with verdict ``post`` and nothing else.
"""
from __future__ import annotations

import asyncio
import logging
from collections import Counter, deque
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Literal, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

import httpx

from orion.schemas.social_bridge import CallSyneRoomMessageV1, ExternalRoomPostRequestV1

from .gif_policy import reconcile_gif_policy_with_reply_text
from .ledger import Lane, Owed, Taken, Thread

if TYPE_CHECKING:
    from .service import SocialRoomBridgeService

logger = logging.getLogger("orion-social-room-bridge")

Outcome = Literal["answered", "silent", "failed", "unreachable", "nothing"]

LANE_PAYLOAD: Dict[str, Dict[str, str]] = {
    "chat": {"mode": "orion"},
    "deep": {"mode": "agent", "llm_route": "deep.thinker.v1"},
}
IDLE_SEC = 1.0
RESTORE_RETRY_SEC = 15.0
RETRY_TURN_SEC = 60.0
HUB_GONE_SEC = 30.0
HUB_TIMEOUT_REST_SEC = 1800.0                       # Hub may still be in that turn: a second one now would be stored twice
DEEP_REST_SEC = 300.0
POST_WAITS_SEC: Tuple[float, ...] = (5.0, 20.0)     # between the three tries of one post
ROW_WAITS_SEC: Tuple[float, ...] = (1.0, 4.0)
ROW_RETRY_SEC = 30.0
MAX_WAITING_ROWS = 5000
STOP_WAIT_SEC = 40.0                                # compose gives the container 45 s to stop
CHECK_DID_NOT_RUN = ("look_failed", "copy_check_failed", "not_checked")     # a hold that says nothing about the reply
CHECKS_FAILING_ALARM = 3                            # that many in a row: Orion's silence there is not their own


def _name(message: CallSyneRoomMessageV1) -> str:
    return str(message.sender_name or message.sender_id or "someone")


def _line(who: str, text: str) -> str:
    """``who: text``. A later line of the text is set in, so that it cannot pass for another person's line or for Orion's."""
    return f"{' '.join(who.split())}: " + "\n    ".join(text.splitlines())


def build_messages(taken: Taken) -> List[Dict[str, Any]]:
    """The thread so far, then what is owed. Hub reads the last one as what was said now."""
    out: List[Dict[str, Any]] = []
    for line in taken.history:
        if line.by_orion:
            out.append({"role": "assistant", "content": line.text, "ts": line.at})
        else:
            out.append({"role": "user", "content": _line(line.who or "someone", line.text), "ts": line.at})
    owed = [o.message for o in taken.owed]
    now = owed[0].text if len(owed) == 1 else "\n".join(_line(_name(m), m.text) for m in owed)
    return [*out, {"role": "user", "content": now, "ts": owed[-1].created_at}]


def describe_open_threads(threads: Sequence[Thread], *, now: float) -> Dict[str, Any]:
    """How many wait, and how long the first has. No words of theirs: Hub's check before a post sees one thread only."""
    since = [t.waiting_since for t in threads if t.waiting_since is not None]
    return {"count": len(threads), "oldest_waiting_sec": round(max(0.0, now - min(since))) if since else 0}


def read_outgoing(result: Mapping[str, Any]) -> Tuple[str, str, str]:
    """(verdict, text, reason) of a Hub answer. ``failed``: the turn did not finish and may be tried again.
    Anything unclear is a hold: an old Hub that sends no ``outgoing`` has checked nothing."""
    outgoing = result.get("outgoing")
    if not isinstance(outgoing, Mapping):
        if result.get("type") in ("turn_error", "turn_deferred"):
            return "failed", "", str(result.get("error") or result.get("reason") or result["type"])[:200]
        return "hold", "", "not_checked"
    verdict = outgoing.get("verdict")
    text = str(outgoing.get("text") or "").strip()
    reason = str(outgoing.get("reason") or "")[:200]
    if verdict == "post":
        return ("post", text, reason) if text else ("hold", "", "blank_reply")
    if verdict == "no_reply":
        return "no_reply", "", reason
    return "hold", "", reason or "no_reason"


class Answerer:
    def __init__(self, service: "SocialRoomBridgeService") -> None:
        self._service = service
        self._ledger = service.ledger
        self._tasks: List[asyncio.Task] = []
        self._finishing: set[asyncio.Task] = set()
        self._chat_busy = False
        self._stopping = False
        self._unwritten: Deque[Tuple[str, str, Any]] = deque()
        self._writing = asyncio.Lock()
        self.ready = False
        self.became: Counter[str] = Counter()       # what became of the turns since the start, for ``GET /ledger``
        self.checks_failing = 0                     # in a row
        self.post_waits: Tuple[float, ...] = POST_WAITS_SEC
        self.row_waits: Tuple[float, ...] = ROW_WAITS_SEC

    def _now(self) -> float:
        return self._service.now()

    # -- start and stop --------------------------------------------------------------------------

    def start(self) -> None:
        if not self._tasks:
            self._tasks = [asyncio.create_task(self._run(), name="callsyne-answers"),
                           asyncio.create_task(self._row_worker(), name="callsyne-rows")]

    async def stop(self) -> None:
        """Workers stop at once. A post that has begun gets to finish and write its row, or a restart answers it again."""
        self._stopping = True
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        if self._finishing:
            _, late = await asyncio.wait(set(self._finishing), timeout=STOP_WAIT_SEC)
            if late:
                logger.error("room_answers_cut_off count=%s", len(late))
        await self.write_waiting_rows()
        for _, kind, event in self._unwritten:
            self._lost(kind, event, "the bridge stopped")

    async def _run(self) -> None:
        while not await self.restore():
            await asyncio.sleep(RESTORE_RETRY_SEC)
        await asyncio.gather(self._chat_worker(), self._deep_worker())

    async def restore(self) -> bool:
        settings = self._service.settings
        try:
            rows = await self._service.hub_client.external_room_messages(
                platform=settings.social_bridge_platform, hours=settings.social_bridge_ledger_hours)
            kept = [row for row in rows if self._service.belongs_in_ledger_row(row)]
            owed = self._ledger.restore(kept, now=self._now())
        except Exception as exc:  # noqa: BLE001 -- no rebuild means no answers, and it is tried again
            logger.warning("room_ledger_restore_failed error=%s; nothing is answered until it works", exc)
            return False
        self.ready = True
        logger.info("room_ledger_restored rows=%s owed=%s", len(kept), owed)
        return True

    # -- the two lanes ---------------------------------------------------------------------------

    async def _chat_worker(self) -> None:
        while True:
            try:
                had = await self.chat_round()
            except Exception:  # noqa: BLE001 -- a worker that dies is a room that never gets an answer again
                logger.exception("room_chat_worker_error")
                had = 0
            if not had:
                await asyncio.sleep(IDLE_SEC)

    async def chat_round(self) -> int:
        """One claim of the chat lane, answered one after another. Returns how many threads it had."""
        keys = self._ledger.claim(self._service.settings.social_bridge_chat_batch, "chat", now=self._now())
        self._chat_busy = bool(keys)
        try:
            for key in keys:
                await self.answer(key, "chat")
        finally:
            self._chat_busy = False
        return len(keys)

    async def _deep_worker(self) -> None:
        while True:
            try:
                outcome = await self.deep_round()
            except Exception:  # noqa: BLE001
                logger.exception("room_deep_worker_error")
                outcome = "failed"
            if outcome in ("failed", "unreachable"):
                await asyncio.sleep(DEEP_REST_SEC)
            elif outcome == "nothing":
                await asyncio.sleep(IDLE_SEC)

    async def deep_round(self) -> Outcome:
        """One waiting thread for the deep lane, if the chat lane is busy."""
        if not self._chat_busy:
            return "nothing"
        keys = self._ledger.claim(1, "deep", now=self._now())
        return await self.answer(keys[0], "deep") if keys else "nothing"

    # -- one thread ------------------------------------------------------------------------------

    async def answer(self, key: str, lane: Lane) -> Outcome:
        """One turn for one claimed thread. Never raises, except when it is cancelled: the claim always ends."""
        try:
            taken = self._ledger.take(key)
            if not taken.owed:
                self._ledger.release(key)
                return "nothing"
            payload, session_id = self._payload(taken, lane)
        except Exception:  # noqa: BLE001
            logger.exception("room_turn_not_built thread=%s", key)
            await self._turn_failed(key, None, lane, "turn_not_built")
            return "failed"
        logger.info("room_orion_invocation_sent thread=%s lane=%s answers=%s", key, lane, ",".join(taken.ids))
        began = self._now()
        try:
            result = await self._service.hub_client.chat(payload=payload, session_id=session_id)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            logger.warning("room_hub_not_reachable thread=%s lane=%s error=%s", key, lane, exc)
            self._ledger.release(key, not_before=self._now() + HUB_GONE_SEC)     # a Hub deploy must not use up a try
            return "unreachable"
        except Exception as exc:  # noqa: BLE001
            reason = "hub_timeout" if isinstance(exc, (httpx.TimeoutException, TimeoutError)) else "hub_request_failed"
            logger.warning("room_hub_chat_failed thread=%s lane=%s reason=%s error=%r", key, lane, reason, exc)
            await self._turn_failed(key, taken, lane, reason,
                                    about={"answers": taken.ids, "lane": lane, "turn_sec": round(self._now() - began, 1)})
            return "failed"
        task = asyncio.create_task(self._finish(taken, result if isinstance(result, dict) else {}, lane, self._now() - began))
        self._finishing.add(task)
        task.add_done_callback(self._finishing.discard)
        return await asyncio.shield(task)

    async def _turn_failed(self, key: str, taken: Optional[Taken], lane: Lane, reason: str, *,
                           about: Optional[Mapping[str, Any]] = None) -> None:
        late = reason == "hub_timeout"
        if lane == "deep" and taken is not None:
            # That lane was at fault. The chat lane may take it now, unless the turn may still be running.
            self._ledger.release(key, not_before=self._now() + HUB_TIMEOUT_REST_SEC if late else 0.0)
            return
        ids = taken.ids if taken is not None else self._ledger.owed_ids(key)
        given_up = self._ledger.failed(key, ids, not_before=self._now() + (HUB_TIMEOUT_REST_SEC if late else RETRY_TURN_SEC))
        await self._skip_rows(given_up, reason, correlation_id=None, extra=about)

    def _count(self, became: str, reason: str) -> None:
        self.became[f"{became}:{reason}" if reason else became] += 1
        if became != "held" or not reason.startswith(CHECK_DID_NOT_RUN):
            self.checks_failing = 0
            return
        self.checks_failing += 1
        if self.checks_failing % CHECKS_FAILING_ALARM == 0:
            logger.error("room_checks_failing in_a_row=%s reason=%s: replies are held because a check could not run, not because "
                         "of what they say", self.checks_failing, reason)

    async def _finish(self, taken: Taken, result: Dict[str, Any], lane: Lane, turn_sec: float) -> Outcome:
        """From Hub's answer to the room and the rows. Shielded from a stop."""
        key = taken.key
        about: Dict[str, Any] = {"answers": taken.ids, "lane": lane, "turn_sec": round(turn_sec, 1)}
        correlation_id = str(result.get("correlation_id") or uuid4())
        try:
            verdict, text, reason = read_outgoing(result)
            logger.info("room_orion_reply_received thread=%s lane=%s correlation_id=%s verdict=%s reason=%s reply_len=%s",
                        key, lane, correlation_id, verdict, reason, len(text))
            if verdict == "failed":
                self._count("turn_failed", "")
                await self._turn_failed(key, taken, lane, "turn_failed", about=about)
                return "failed"
            if verdict == "post" and reason:
                about["changed"] = reason       # the second look took something out
            if verdict != "post" or self._service.settings.social_bridge_dry_run:
                self._ledger.settle(key, taken.ids)
                became = {"post": "dry_run", "hold": "held"}.get(verdict, "no_reply")
                self._count(became, "" if verdict == "post" else reason)
                if verdict == "post":
                    # Kept so that Juniper can read what would have been posted.
                    await self._skip_rows(taken.owed, became, correlation_id=correlation_id, extra={**about, "reply_text": text})
                    self._service.record_outbound(taken, gif_policy=self._gif_policy(taken, text))
                else:
                    await self._skip_rows(taken.owed, became, correlation_id=correlation_id,
                                          extra={**about, **({"held_for": reason} if reason else {})})
                return "silent"
            return await self._post(taken, text, correlation_id, about)
        except Exception:  # noqa: BLE001
            logger.exception("room_answer_not_finished thread=%s correlation_id=%s", key, correlation_id)
            if self._ledger.settle_if_claimed(key, taken.ids, lane):
                await self._skip_rows(taken.owed, "answer_error", correlation_id=correlation_id, extra=about)
            return "failed"

    def _gif_policy(self, taken: Taken, text: str) -> Any:
        policy = taken.owed[-1].extras.get("gif_policy")
        return reconcile_gif_policy_with_reply_text(policy=policy, reply_text=text) if policy is not None else None

    async def _post(self, taken: Taken, text: str, correlation_id: str, about: Mapping[str, Any]) -> Outcome:
        service, message = self._service, taken.owed[-1].message
        gif_policy = self._gif_policy(taken, text)
        request = ExternalRoomPostRequestV1(
            platform=message.platform, room_id=message.room_id, thread_id=message.thread_id, correlation_id=correlation_id,
            reply_to_message_id=message.message_id, text=text,
            metadata={"source": service.settings.service_name, "chat_profile": "social_room",
                      "inbound_message_id": message.message_id} | service._gif_transport_metadata(gif_policy))
        raw: Dict[str, Any] = {}
        error, refused = "", False
        for attempt in range(len(self.post_waits) + 1):
            try:
                raw = await service.callsyne_client.post_message(request)
                error = ""
                break
            except Exception as exc:  # noqa: BLE001
                error = str(exc) or type(exc).__name__
                refused = _surely_not_posted(exc)
                body = exc.response.text[:240].replace("\n", " ") if isinstance(exc, httpx.HTTPStatusError) else ""
                logger.warning("room_outbound_post_failed thread=%s try=%s correlation_id=%s refused=%s error=%s body=%s",
                               taken.key, attempt + 1, correlation_id, refused, error, body)
                if not refused or attempt == len(self.post_waits):
                    break
                if self._stopping:
                    self._ledger.release(taken.key)     # not posted and no row: the next start answers it
                    return "failed"
                await asyncio.sleep(self.post_waits[attempt])
        posted_id = "" if error else str(raw.get("message_id") or raw.get("id") or "").strip()
        event = service._delivery_event(
            message, correlation_id=correlation_id, reply_text=text, posted_message_id=posted_id,
            delivery_raw={"error": error} if error else raw, delivery_ok=not error, delivery_error=error or None,
            gif_policy=gif_policy, about=about)
        self._count("posted" if not error else "post_failed" if refused else "post_unconfirmed", "")
        if error:
            self._ledger.settle(taken.key, taken.ids)
            await self._row(service.settings.room_delivery_channel, "external.room.post.result.v1", event)
            await self._skip_rows(taken.owed, "post_failed" if refused else "post_unconfirmed", correlation_id=correlation_id, extra=about)
            return "failed" if refused else "silent"
        self._ledger.settle(taken.key, taken.ids, reply=text, at=event.observed_at, message_id=event.transport_message_id)
        service.record_outbound(taken, gif_policy=gif_policy)
        logger.info("room_outbound_post_succeeded thread=%s answers=%s outbound_message_id=%s correlation_id=%s",
                    taken.key, ",".join(taken.ids), posted_id, correlation_id)
        await self._row(service.settings.room_delivery_channel, "external.room.post.result.v1", event)
        return "answered"

    # -- the record ------------------------------------------------------------------------------

    async def write_row(self, channel: str, kind: str, event: Any, *, waits: Sequence[float] = ()) -> None:
        """A row that is lost makes a restart answer again, or forget what was asked. So a publish that failed, or that
        no database writer heard, is tried again: after ``waits``, then from the waiting rows until it is heard."""
        if await self.write_waiting_rows():
            self._keep(channel, kind, event)        # behind the older ones: a rebuild reads the rows in the order they were stored
            return
        for wait in (*waits, None):
            try:
                await self._service.publish_heard(channel, kind, event)
                return
            except (ValueError, TypeError) as exc:
                self._lost(kind, event, exc)
                return
            except Exception as exc:  # noqa: BLE001
                if wait is None:
                    logger.error("room_row_waiting kind=%s message_id=%s error=%s", kind, event.transport_message_id, exc)
                    self._keep(channel, kind, event)
                    return
                await asyncio.sleep(wait)

    def _keep(self, channel: str, kind: str, event: Any) -> None:
        self._unwritten.append((channel, kind, event))
        if len(self._unwritten) > MAX_WAITING_ROWS:
            _, old_kind, old = self._unwritten.popleft()
            self._lost(old_kind, old, "too many rows wait")

    @staticmethod
    def _lost(kind: str, event: Any, why: Any) -> None:
        logger.error("room_row_lost kind=%s message_id=%s error=%s", kind, event.transport_message_id, why)

    async def _row(self, channel: str, kind: str, event: Any) -> None:
        await self.write_row(channel, kind, event, waits=self.row_waits)

    async def write_waiting_rows(self) -> int:
        """Oldest first, and it stops when nobody hears them. A row that can never be written is dropped with an error, so it
        does not hold up the rest. Returns how many still wait."""
        async with self._writing:
            while self._unwritten:
                row = self._unwritten[0]
                channel, kind, event = row
                try:
                    await self._service.publish_heard(channel, kind, event)
                    logger.info("room_row_written_late kind=%s message_id=%s", kind, event.transport_message_id)
                except (ValueError, TypeError) as exc:
                    self._lost(kind, event, exc)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("room_rows_still_waiting count=%s error=%s", len(self._unwritten), exc)
                    break
                if self._unwritten and self._unwritten[0] is row:
                    self._unwritten.popleft()
            return len(self._unwritten)

    async def _row_worker(self) -> None:
        while True:
            await asyncio.sleep(ROW_RETRY_SEC)
            await self.write_waiting_rows()

    async def _skip_rows(self, owed: Sequence[Owed], reason: str, *, correlation_id: Optional[str],
                         extra: Optional[Mapping[str, Any]] = None) -> None:
        for one in owed:
            logger.info("room_turn_skipped room_id=%s message_id=%s reason=%s", one.message.room_id, one.message.message_id, reason)
            event = self._service._skip_event(one.message, reason, correlation_id=correlation_id,
                                              decision=one.extras.get("decision"), extra=extra)
            await self._row(self._service.settings.room_skipped_channel, "external.room.turn.skipped.v1", event)

    # -- what Hub is asked -----------------------------------------------------------------------

    def _payload(self, taken: Taken, lane: Lane) -> Tuple[Dict[str, Any], str]:
        settings, last = self._service.settings, taken.owed[-1].message
        people = {m.sender_id: {"participant_id": m.sender_id, "participant_name": m.sender_name,
                                "participant_kind": m.sender_kind} for m in (o.message for o in taken.owed)}
        payload = {
            **LANE_PAYLOAD[lane],
            "messages": build_messages(taken),
            "chat_profile": "social_room",
            "user_id": last.sender_id,
            "use_recall": settings.social_bridge_use_recall,
            "disable_tts": True,
            "no_write": settings.social_bridge_dry_run,     # nobody gets the reply, so Orion must not remember saying it
            "external_room": {
                "platform": last.platform, "room_id": last.room_id, "thread_id": last.thread_id,
                "transport_message_id": last.message_id, "reply_to_message_id": last.reply_to_message_id,
                "answers": taken.ids,
            },
            "external_participant": people[last.sender_id],
            "external_participants": list(people.values()),
            "open_threads": describe_open_threads(self._ledger.open_threads(besides=taken.key), now=self._now()),
        }
        return payload, self._service._session_id(last)


def _surely_not_posted(exc: Exception) -> bool:
    """Only then may the same text be sent again: a timeout or a server error may have posted it."""
    if isinstance(exc, httpx.HTTPStatusError):
        return 400 <= exc.response.status_code < 500
    return isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))
