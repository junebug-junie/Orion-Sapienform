"""A durable chat message between its page and the attempts that answer it.

Design: docs/superpowers/specs/2026-12-23-durable-chat-cutover-design.md.

durable-runs asks Hub for each attempt (``curiosity_investigation._turn_result_for``), so an attempt runs in this process
but not in the page's own turn. One ``ChatMessage`` joins the two, by message id:

* the page's lane calls ``answer_durably`` and waits for the message's one outcome;
* each attempt writes its frames to an ``AttemptPage``, which puts the message id on them and decides what she may see.

She sees one reply. A final is recorded as shown (``chat_turn_path.mark_shown``) before it is sent, and an attempt whose
reply will be retried sends none. An error is held back while a retry is left: the page gets ``turn_retry`` instead.

An attempt can have no page: Hub restarted, and she has not come back. It then runs and saves as always. When a page
connects, ``messages_to_resume`` says which messages it should have again, and its lane calls ``rejoin`` for each one.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Awaitable, Mapping, Optional, Protocol

from pydantic import ValidationError

from orion.core.bus.bus_schemas import ServiceRef
from orion.hub import chat_turn_path as path
from orion.hub.chat_turn_idempotency import shown_pictures_of
from orion.hub.durable_chat_reply import attempt_run, run_with_text, saved_reply
from orion.hub.durable_chat_submit import submit_durable_chat_turn
from orion.schemas.chat_turn_run import CHAT_ORION_TURN_STEP_KEY, CHAT_ORION_TURN_WORKFLOW, ChatOrionTurnBriefV1, chat_turn_run_id
from scripts.autopilot_lines import autopilot_lines
from scripts.turn_cancel import cancel_in_flight_turn

logger = logging.getLogger("orion-hub.durable_chat")


class ChatPage(Protocol):
    """One browser page waiting for a message."""

    @property
    def open(self) -> bool: ...

    async def send(self, frame: dict[str, Any]) -> bool:
        """True when the page took it."""


RUN_POLL_SEC = 5.0
# durable-runs could not be read for this long: her page says so. A restart is shorter.
RUN_UNREACHABLE_SEC = 30.0
# A run nobody has registered this long after its submit is not coming.
RUN_MISSING_SEC = 180.0
# The brief's own ceiling. Hub's live chat waits longer than this; a run's step can not.
ATTEMPT_MAX_SEC = 7200.0
# How long a message may wait for a GPU, on top of one attempt's time.
QUEUE_MAX_SEC = 3600.0
# A message older than this is not given back to a page that connects.
RESUME_MAX_AGE_SEC = 24 * 3600.0
OPEN_TURNS_MAX = 20
_RUN_ENDED = ("completed", "failed", "cancelled", "abandoned")

ANSWERED, DECLINED, STOPPED, FAILED = "answered", "declined", "stopped", "failed"
# Live chat took the message, on the page that sent it.
GONE_LIVE = "live"


@dataclass(eq=False)
class ChatMessage:
    chat_id: str
    session_id: str
    pages: list[ChatPage] = field(default_factory=list)
    brief: Optional[ChatOrionTurnBriefV1] = None
    # What only this Hub process knows about the message. After a restart an attempt reads these from the database.
    reply_stamp: Optional[dict[str, Any]] = None
    continuity: Optional[list[dict[str, Any]]] = None
    presence: Optional[dict[str, Any]] = None
    attempt_id: Optional[str] = None
    # Why the last attempt gave no reply. Shown only if no attempt gives one.
    error: Optional[dict[str, Any]] = None
    # (how it ended, the frames that ended it)
    outcome: "asyncio.Future[tuple[str, list[dict[str, Any]]]]" = field(
        default_factory=lambda: asyncio.get_running_loop().create_future())
    # Held while a reply is being shown or the message is being stopped: one of them wins.
    deciding: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Two pages can see the run's end at once: one of them settles it.
    ending: asyncio.Lock = field(default_factory=asyncio.Lock)
    # The final frame of an attempt that is still sending its last frames.
    final: Optional[dict[str, Any]] = None
    users: int = 0

    @property
    def over(self) -> bool:
        return self.outcome.done()

    def end(self, how: str, *frames: dict[str, Any]) -> None:
        if not self.over:
            self.outcome.set_result((how, list(frames)))

    async def send(self, frame: dict[str, Any], *, to: Optional[ChatPage] = None) -> bool:
        took = False
        for page in [to] if to is not None else list(self.pages):
            try:
                took = bool(await page.send(frame)) or took
            except Exception:  # noqa: BLE001 -- one page's trouble must not end the turn
                logger.warning("durable_chat_send_failed corr=%s", self.chat_id, exc_info=True)
        return took

    async def show(self, pool: Any, frame: dict[str, Any], *, turn_id: str, attempt: Optional[int],
                   to: Optional[ChatPage] = None) -> bool:
        """Put one reply on her page, once. False: she already read another one, or the message is closed."""
        if not self.pages:
            return True
        try:
            first = await path.mark_shown(pool, chat_correlation_id=self.chat_id, turn_id=turn_id, attempt=attempt,
                                          text=str(frame.get("llm_response") or ""))
        except Exception:  # noqa: BLE001 -- the reply is saved, so a later attempt hands back this same one
            logger.warning("durable_chat_mark_shown_failed corr=%s", self.chat_id, exc_info=True)
            first = True
        if not first:
            logger.info("durable_chat_reply_not_shown corr=%s turn=%s reason=already_shown_or_closed", self.chat_id, turn_id)
            return False
        if not await self.send(frame, to=to):
            with contextlib.suppress(Exception):
                await path.unmark_shown(pool, chat_correlation_id=self.chat_id, turn_id=turn_id)
        return True


_MESSAGES: dict[str, ChatMessage] = {}


@contextlib.asynccontextmanager
async def message_for(chat_id: str, session_id: str) -> AsyncIterator[ChatMessage]:
    """The message's one entry, kept while its lane or an attempt uses it."""
    message = _MESSAGES.get(chat_id)
    if message is None:
        message = _MESSAGES[chat_id] = ChatMessage(chat_id=chat_id, session_id=session_id)
    message.users += 1
    try:
        yield message
    finally:
        message.users -= 1
        if message.users == 0:
            _MESSAGES.pop(chat_id, None)


def running_attempt(chat_id: str) -> Optional[str]:
    """The turn id of the attempt that answers this message now, or None when it is not a durable one."""
    message = _MESSAGES.get(chat_id)
    return message.attempt_id if message is not None else None


class AttemptPage:
    """The socket one attempt writes to (``run_unified_turn``)."""

    def __init__(self, message: ChatMessage, *, pool: Any, attempt_id: str, attempt: int, retry_remains: bool,
                 max_attempts: Optional[int]) -> None:
        self._message, self._pool, self._attempt_id, self._attempt = message, pool, attempt_id, attempt
        self._retry_remains, self._max_attempts = retry_remains, max_attempts
        # Orion chose not to answer. That ends the message: it is not asked again.
        self.declined = False
        message.attempt_id, message.error, message.final = attempt_id, None, None

    async def send_json(self, frame: dict[str, Any]) -> None:
        message = self._message
        kind = frame.get("type")
        if message.over or (kind is None and "kind" not in frame and frame.get("state") == "idle"):
            return    # the lane says idle when the message is over, not when one attempt is
        frame = {**frame, "correlation_id": message.chat_id, "attempt_correlation_id": self._attempt_id,
                 "attempt": self._attempt}
        if kind == "final":
            await self._final(frame)
        elif kind == "turn_deferred" and frame.get("disposition") in ("defer", "refuse"):
            await self._decline(frame)
        elif kind in ("turn_error", "turn_deferred"):
            message.error = frame
        else:
            await message.send(frame)

    async def _final(self, frame: dict[str, Any]) -> None:
        message = self._message
        withheld = frame.pop("chat_withheld", None)
        if withheld:
            message.error = {"type": "turn_error", "phase": "harness", "correlation_id": message.chat_id,
                             "attempt": self._attempt, "finalize_ran": True, "error": withheld}
            return
        async with message.deciding:
            if not message.over and await message.show(self._pool, frame, turn_id=self._attempt_id, attempt=self._attempt):
                message.final = frame

    async def _decline(self, frame: dict[str, Any]) -> None:
        message = self._message
        self.declined = True
        async with message.deciding:
            if message.over:
                return
            try:
                await path.close_message(self._pool, chat_correlation_id=message.chat_id, reason=path.CLOSED_DECLINED)
            except Exception:  # noqa: BLE001 -- the attempt's own refusal still ends the run
                logger.warning("durable_chat_close_failed corr=%s", message.chat_id, exc_info=True)
            await message.send(frame)
            message.end(DECLINED, frame)

    async def finish(self, *, error: Optional[str]) -> None:
        """The attempt is over. Its last frames come after its final, so the message ends here and not at the final."""
        message = self._message
        if message.over:
            return
        if message.final is not None:
            message.end(ANSWERED, message.final)
            return
        if message.error is None and error is None:
            return    # its reply was refused: another one was shown. The run's end says so to the page.
        if message.error is None:
            message.error = {"type": "turn_error", "phase": "hub", "correlation_id": message.chat_id,
                             "attempt": self._attempt, "finalize_ran": False, "error": error}
        reason = message.error.get("error") or message.error.get("reason")
        # The same test as durable-runs' harness_step.py: then it waits and runs this same attempt again.
        no_gpu = path.refused_for_no_gpu(reason, model_answered=message.error.get("model_answered"))
        pool_unreachable = bool(no_gpu and path.refused_for_pool_unreachable(reason))
        if self._retry_remains or no_gpu:
            await message.send({
                "type": "turn_retry", "correlation_id": message.chat_id, "attempt_correlation_id": self._attempt_id,
                "attempt": self._attempt, "next_attempt": self._attempt + (0 if no_gpu else 1),
                "max_attempts": self._max_attempts, "waits_for_gpu": no_gpu,
                "pool_unreachable": pool_unreachable, "reason": reason})


def _final_frame(message: ChatMessage, text: str, *, turn_id: Optional[str], attempt: Optional[int], **extra: Any) -> dict[str, Any]:
    return {"type": "final", "correlation_id": message.chat_id, "attempt_correlation_id": turn_id, "attempt": attempt,
            "mode": "orion", "llm_response": text, "finalize_ran": True, **extra}


async def _known_extras(pool: Any, turn_id: Optional[str]) -> dict[str, Any]:
    """From the attempt's own record: which other messages this reply answers, or that it has nothing to add."""
    from orion.hub.turn_orchestrator import reply_extras

    try:
        return reply_extras(await attempt_run(pool, turn_id))
    except Exception:  # noqa: BLE001 -- the reply is shown all the same, and a message it read may get a turn of its own
        logger.warning("durable_chat_reply_extras_unread turn=%s", turn_id, exc_info=True)
        return {}


async def show_saved(message: ChatMessage, pool: Any, bus: Any, text: str, *, turn_id: Optional[str], attempt: Optional[int],
                     **extra: Any) -> None:
    """A reply that exists without an attempt running now: an earlier one saved it, or the run ended holding it."""
    async with message.deciding:
        if message.over:
            return
        frame = _final_frame(message, text, turn_id=turn_id, attempt=attempt, **await _known_extras(pool, turn_id), **extra)
        pictures = await shown_pictures_of(bus, chat_correlation_id=message.chat_id)
        if pictures:
            frame["attachments"] = pictures
        shown = await message.show(pool, frame, turn_id=turn_id or message.chat_id, attempt=attempt)
        message.end(ANSWERED, *([frame] if shown else []))


# --- the page's side -------------------------------------------------------


def brief_for(
    data: Mapping[str, Any], *, chat_id: str, session_id: Any, text: str, mode: str, reply_stamp: Mapping[str, Any],
    sent_at: str, outside_docker: bool, attempt_sec: float,
) -> Optional[ChatOrionTurnBriefV1]:
    """The run's whole input, or None when this message can not be one (live chat then answers it)."""
    from orion.hub.turn_orchestrator import _resolve_fcc_model_label

    try:
        return ChatOrionTurnBriefV1(
            chat=CHAT_ORION_TURN_WORKFLOW, chat_correlation_id=chat_id, session_id=str(session_id or ""), message=text,
            sent_at=sent_at, mode=mode, fcc_model_label=_resolve_fcc_model_label(dict(data), mode),
            client_meta=dict(reply_stamp) or None, attachments=data.get("attachments") or [],
            timeout_sec=min(ATTEMPT_MAX_SEC, attempt_sec), user_id=data.get("user_id"),
            surface_context=data.get("surface_context") or None, utterance_origin="juniper",
            turn_origin=data.get("turn_origin") or None, chat_history_source=data.get("chat_history_source") or None,
            caller_outside_docker=outside_docker, disable_tts=bool(data.get("disable_tts")))
    except ValidationError as exc:
        logger.warning("durable_chat_not_a_brief corr=%s err=%s", chat_id, exc.errors(include_input=False, include_url=False))
        return None


async def answer_durably(
    brief: ChatOrionTurnBriefV1, *, bus: Any, pool: Any, runs: Any, source: ServiceRef, page: ChatPage,
    reply_stamp: dict[str, Any], continuity: list[dict[str, Any]], presence: Any = None,
) -> Optional[list[dict[str, Any]]]:
    """Her message's frames once it is over, or None when live chat may answer it instead."""
    async with message_for(brief.chat_correlation_id, brief.session_id) as message:
        message.pages.append(page)
        message.brief, message.reply_stamp, message.continuity = brief, reply_stamp, continuity
        message.presence = dict(presence) if isinstance(presence, Mapping) else None
        deadline = _deadline(brief)
        submit = asyncio.create_task(submit_durable_chat_turn(bus, pool, brief, source=source, deadline_at=deadline))
        try:
            await asyncio.wait({submit, message.outcome}, return_when=asyncio.FIRST_COMPLETED)
            if not submit.done():
                # Stopped before the run was confirmed: the claim or the run may appear after the first stop.
                _in_background(_stop_after_submit(submit, message, bus=bus, pool=pool, runs=runs))
            elif not message.over:
                result = submit.result()
                if result["live_may_answer"]:
                    message.end(GONE_LIVE)
                    return None
                if not result["accepted"] and result["attempts"] == 0:
                    await _fail(message, pool, f"durable_chat_refused: {result['error']}")
                else:
                    await _wait(message, brief, page, bus=bus, pool=pool, runs=runs, deadline=deadline)
        except asyncio.CancelledError:
            submit.cancel()
            raise
        how, frames = message.outcome.result()
        logger.info("durable_chat_message_over corr=%s how=%s", message.chat_id, how)
        return frames


def _deadline(brief: ChatOrionTurnBriefV1) -> datetime:
    return brief.sent_at + timedelta(seconds=QUEUE_MAX_SEC + brief.timeout_sec)


# --- a page that comes back ------------------------------------------------


async def messages_to_resume(pool: Any, *, session_id: str, open_turns: Any) -> list[ChatOrionTurnBriefV1]:
    """The messages a page that just connected should have again, in the order she sent them: those it still waits for
    (``open_turns``, message ids), and those of its session that no open page has and whose end she was never shown."""
    named = [str(item)[:128] for item in open_turns if isinstance(item, str)][:OPEN_TURNS_MAX] if isinstance(open_turns, list) else []
    found: dict[str, ChatOrionTurnBriefV1] = {}
    try:
        rows = await path.messages_to_resume(pool, session_id=session_id, named=named, max_age_sec=RESUME_MAX_AGE_SEC) if pool else []
    except Exception:  # noqa: BLE001 -- what this process still runs is given back all the same
        logger.warning("durable_chat_resume_unread session=%s", session_id, exc_info=True)
        rows = []
    for row in rows:
        try:
            raw = row["brief"]
            found[row["chat_correlation_id"]] = ChatOrionTurnBriefV1.model_validate(json.loads(raw) if isinstance(raw, str) else raw)
        except ValueError as exc:
            logger.warning("durable_chat_resume_brief_unreadable corr=%s err=%s", row["chat_correlation_id"], type(exc).__name__)
    for chat_id, message in _MESSAGES.items():
        if message.session_id != session_id:
            continue
        if message.over and message.outcome.result()[0] != ANSWERED:
            found.pop(chat_id, None)    # stopped, declined or failed: the page that had it was told
        elif message.brief is not None and (chat_id in named or (message.final is None and not message.over)):
            found[chat_id] = message.brief    # also one whose run is not registered yet
        if chat_id not in named and any(page.open for page in message.pages):
            found.pop(chat_id, None)
    return sorted(found.values(), key=lambda brief: brief.sent_at)


async def rejoin(brief: ChatOrionTurnBriefV1, *, bus: Any, pool: Any, runs: Any, page: ChatPage) -> list[dict[str, Any]]:
    """``answer_durably`` for a message whose run exists already: its frames once it is over."""
    async with message_for(brief.chat_correlation_id, brief.session_id) as message:
        message.brief = message.brief or brief
        async with message.deciding:    # so a reply is either sent to this page by its attempt, or found here
            message.pages.append(page)
            over = message.over
            sent = message.outcome.result()[1] if over else [message.final] if message.final is not None else []
            for frame in sent:
                if frame.get("type") == "final":
                    await message.show(pool, frame, turn_id=str(frame.get("attempt_correlation_id") or message.chat_id),
                                       attempt=frame.get("attempt"), to=page)
                else:
                    await message.send(frame, to=page)
        if not over:
            if not sent:
                await _show_known_reply(message, pool, bus)
            await _wait(message, brief, page, bus=bus, pool=pool, runs=runs, deadline=_deadline(brief), look_now=True)
        how, frames = message.outcome.result()
        if how == GONE_LIVE:
            frames = [{"type": "turn_error", "phase": "durable", "correlation_id": message.chat_id, "finalize_ran": False,
                       "error": "live chat answered this message on the connection that dropped; that reply is not shown here"}]
            await message.send(frames[0], to=page)
        logger.info("durable_chat_message_rejoined corr=%s how=%s", message.chat_id, how)
        return frames


async def _show_known_reply(message: ChatMessage, pool: Any, bus: Any) -> None:
    """The reply she was sent before, else the one that is saved. The one she was sent goes first: it is what she may have read."""
    try:
        shown = await path.shown_reply(pool, chat_correlation_id=message.chat_id)
        saved = None if shown else await saved_reply(pool, chat_correlation_id=message.chat_id)
    except Exception:  # noqa: BLE001 -- the run's end still brings it
        logger.warning("durable_chat_known_reply_unread corr=%s", message.chat_id, exc_info=True)
        return
    if shown:
        await show_saved(message, pool, bus, shown["shown_text"], turn_id=shown["shown_turn_id"], attempt=shown["shown_attempt"])
    elif saved is not None:
        await show_saved(message, pool, bus, saved.text, turn_id=saved.turn_id, attempt=saved.attempt)


async def stop_unjoined(brief: ChatOrionTurnBriefV1, *, bus: Any, pool: Any, runs: Any) -> None:
    """She pressed Stop on a message given back to her page while it still waited for its lane, so no page joined it."""
    async with message_for(brief.chat_correlation_id, brief.session_id):
        await stop_message(brief.chat_correlation_id, bus=bus, pool=pool, runs=runs)


async def stop_message(chat_id: str, *, bus: Any, pool: Any, runs: Any) -> bool:
    """She pressed Stop. False: this is not a durable message, so the caller stops it as live chat."""
    message = _MESSAGES.get(chat_id)
    if message is None:
        return False
    async with message.deciding:
        if message.over or message.final is not None:
            return True    # her reply is already on the page
        message.end(STOPPED)
        await _close_and_cancel(message, bus=bus, pool=pool, runs=runs)
    return True


async def _close_and_cancel(message: ChatMessage, *, bus: Any, pool: Any, runs: Any) -> None:
    try:
        await path.close_message(pool, chat_correlation_id=message.chat_id, reason=path.CLOSED_STOPPED)
    except Exception:  # noqa: BLE001 -- the run is cancelled as well
        logger.warning("durable_chat_close_failed corr=%s", message.chat_id, exc_info=True)
    if message.attempt_id:
        await cancel_in_flight_turn(bus=bus, correlation_id=message.attempt_id, kind="orion", reason="user_stop")
    _in_background(_cancel_run(message.chat_id, runs))


async def _cancel_run(chat_id: str, runs: Any) -> None:
    try:
        await runs.cancel(chat_turn_run_id(chat_id))
    except Exception:  # noqa: BLE001 -- the closed row refuses every later attempt
        logger.warning("durable_chat_cancel_run_failed corr=%s", chat_id, exc_info=True)


async def _stop_after_submit(submit: "asyncio.Task[Any]", message: ChatMessage, *, bus: Any, pool: Any, runs: Any) -> None:
    with contextlib.suppress(Exception):
        await submit
    if message.outcome.result()[0] == STOPPED:
        await _close_and_cancel(message, bus=bus, pool=pool, runs=runs)


async def _wait(message: ChatMessage, brief: ChatOrionTurnBriefV1, page: ChatPage, *, bus: Any, pool: Any, runs: Any,
                deadline: datetime, look_now: bool = False) -> None:
    """Until an attempt ends the message, or its run ends without one. ``page`` is told when durable-runs is away."""
    run_id, missing_since = chat_turn_run_id(message.chat_id), None
    unread_since, said_unreachable = None, False
    while True:
        await asyncio.wait({message.outcome}, timeout=0 if look_now else RUN_POLL_SEC)
        look_now = False
        if message.over:
            return
        now = datetime.now(timezone.utc)
        try:
            run = await runs.get_run(run_id)
        except Exception as exc:  # noqa: BLE001 -- durable-runs is restarting: the run is still there
            if message.over:    # she pressed Stop, or an attempt answered, while this waited
                return
            if now > deadline + timedelta(seconds=path.UNANSWERED_GRACE_SEC):
                await _fail(message, pool, f"durable_runs_unreachable: {exc}")
                continue
            unread_since = unread_since or now
            if not said_unreachable and (datetime.now(timezone.utc) - unread_since).total_seconds() >= RUN_UNREACHABLE_SEC:
                said_unreachable = True
                logger.warning("durable_chat_runs_unreachable corr=%s err=%s", message.chat_id, exc)
                await message.send(_service_frame(message, reachable=False), to=page)
            continue
        if message.over:
            return
        if said_unreachable:
            await message.send(_service_frame(message, reachable=True), to=page)
        unread_since, said_unreachable = None, False
        if run is None:
            missing_since = missing_since or now
            if (now - missing_since).total_seconds() >= RUN_MISSING_SEC:
                await _fail(message, pool, "durable_run_never_registered")
            continue
        missing_since = None
        if run.get("status") in _RUN_ENDED:
            async with message.ending:
                if not message.over:
                    await _end_with_run(message, brief, run, bus=bus, pool=pool)
            return


def _service_frame(message: ChatMessage, *, reachable: bool) -> dict[str, Any]:
    return {"type": "turn_service", "correlation_id": message.chat_id, "service": "orion-durable-runs", "reachable": reachable}


async def _end_with_run(message: ChatMessage, brief: ChatOrionTurnBriefV1, run: Mapping[str, Any], *, bus: Any, pool: Any) -> None:
    step = (run.get("harness_steps") or {}).get(CHAT_ORION_TURN_STEP_KEY) or {}
    text, turn_id = str(step.get("text") or "").strip(), step.get("turn_correlation_id")
    reply = None
    try:
        reply = await saved_reply(pool, chat_correlation_id=message.chat_id)
    except Exception:  # noqa: BLE001 -- the run's own copy is shown instead
        logger.warning("durable_chat_saved_reply_unread corr=%s", message.chat_id, exc_info=True)
    if reply is not None:
        await show_saved(message, pool, bus, reply.text, turn_id=reply.turn_id, attempt=reply.attempt)
    elif run.get("status") == "completed" and text:
        if step.get("cut_short"):
            # The run ran out of attempts holding an unfinished reply that Hub was told not to save. It is all she gets.
            try:
                await _save_reply(brief, text, turn_id=str(turn_id or message.chat_id), attempt=step.get("attempts"),
                                  bus=bus, pool=pool, reply_stamp=message.reply_stamp)
            except Exception:  # noqa: BLE001 -- she still sees it, and save_lost_reply tries again
                logger.error("durable_chat_kept_text_not_saved corr=%s", message.chat_id, exc_info=True)
                # She has the reply. No judge's answer reaches its quick ack now, and that is all that is known of it.
                autopilot_lines.answered([message.chat_id], answered_in=message.chat_id, session_id=brief.session_id, seen=[message.chat_id])
        await show_saved(message, pool, bus, text, turn_id=turn_id, attempt=step.get("attempts"), cut_short=bool(step.get("cut_short")))
    else:
        await _fail(message, pool, str(run.get("error") or f"durable_run_{run.get('status')}"))


class RunUnreadable(RuntimeError):
    """orion-durable-runs could not be asked what a run ended with."""


async def save_lost_reply(row: Mapping[str, Any], *, bus: Any, pool: Any, runs: Any) -> bool:
    """Save the reply of a message whose run ended without a row in the chat tables (``path.replies_to_save``): the one she was
    shown, else the one the run ended with. False: there is no reply to save. Raises ``RunUnreadable`` when the run could not be read, anything else when the
    reply could not be sent."""
    chat_id = str(row["chat_correlation_id"])
    if row["shown_turn_id"]:    # what she read, also when the run ended holding another text
        text, turn_id, attempt = str(row["shown_text"] or "").strip(), row["shown_turn_id"], row["shown_attempt"]
    else:
        try:
            run = await runs.get_run(chat_turn_run_id(chat_id)) or {}
        except Exception as exc:
            raise RunUnreadable(str(exc) or type(exc).__name__) from exc
        step = (run.get("harness_steps") or {}).get(CHAT_ORION_TURN_STEP_KEY) or {}
        text, turn_id, attempt = str(step.get("text") or "").strip(), step.get("turn_correlation_id"), step.get("attempts")
    if not text:
        return False
    raw = row["brief"]
    brief = ChatOrionTurnBriefV1.model_validate(json.loads(raw) if isinstance(raw, str) else raw)
    # Once she was told that there is no reply, one that lands later promised her nothing and expects no answer.
    await _save_reply(brief, text, turn_id=str(turn_id or chat_id), attempt=attempt, bus=bus, pool=pool, reply_stamp=None,
                      open_acts=row["unanswered_at"] is None)
    return True


async def _save_reply(brief: ChatOrionTurnBriefV1, text: str, *, turn_id: str, attempt: Optional[int], bus: Any, pool: Any,
                      reply_stamp: Optional[dict[str, Any]], open_acts: bool = True) -> None:
    """Save ``text`` as the message's reply, as the attempt ``turn_id`` would have."""
    from orion.hub.turn_orchestrator import settle_saved_reply
    from scripts.curiosity_investigation import _chat_turn_payload

    run = run_with_text(await attempt_run(pool, turn_id), turn_id=turn_id, text=text)
    await settle_saved_reply(
        bus=bus, run=run, turn_id=turn_id,
        persist_correlation_id=brief.chat_correlation_id, in_history=False, session_id=brief.session_id,
        user_message=brief.message,
        payload=_chat_turn_payload(
            source="chat", mode=brief.mode, fcc_model_label=brief.fcc_model_label, user_id=brief.user_id,
            surface_context=brief.surface_context, attachments=brief.attachments,
            history_source=brief.chat_history_source, turn_origin=brief.turn_origin),
        utterance_origin=brief.utterance_origin, client_meta=dict(reply_stamp or brief.client_meta or {}) or None,
        turn_origin=brief.turn_origin, persist_attempt=attempt, user_sent_at=brief.sent_at.isoformat(),
        open_acts=open_acts)


async def _fail(message: ChatMessage, pool: Any, error: str) -> None:
    async with message.deciding:
        if message.over:
            return
        if "chat_durable_disabled" in error:
            error = "Durable chat was switched off while this message was running. No reply was saved. Please send it again."
        frame = message.error or {"type": "turn_error", "phase": "durable", "correlation_id": message.chat_id,
                                  "finalize_ran": False, "error": error[:400]}
        logger.warning("durable_chat_message_failed corr=%s error=%s", message.chat_id, error[:400])
        if await message.send(frame):
            try:    # she knows now: the sweep must not tell her a second time
                await path.mark_told(pool, chat_correlation_id=message.chat_id)
            except Exception:  # noqa: BLE001
                logger.warning("durable_chat_mark_told_failed corr=%s", message.chat_id, exc_info=True)
        message.end(FAILED, frame)


_TASKS: set["asyncio.Task[Any]"] = set()


def _in_background(work: Awaitable[Any]) -> None:
    task = asyncio.ensure_future(work)
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)
