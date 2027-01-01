"""A message Juniper sends while her turn runs is offered to that turn, which reads it at its next step and answers both.

Design: docs/superpowers/specs/2026-12-29-quick-ack-design.md, part 4. The governor's side is app/interject_listener.py, the
motor's is orion/fcc/interject.py.

The message keeps its place in the lane all the time. The running turn's final frame names the messages it read
(``interjections``); those start no turn of their own. Every other one runs when its turn comes, as it always did, also when
the running turn failed or was stopped after it had read the message. So she is answered once: never twice, never not at all.

Two kinds of message are never offered, and run as their own turn: one too long for the mailbox, and her answer to something
Orion sent unprompted after the running turn began (its saved row has to say what it answers).
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.fcc.interject import TEXT_MAX_CHARS
from orion.schemas.harness_finalize import HarnessInterjectionV1, HarnessRunInterjectResultV1, HarnessRunInterjectV1
from scripts.turn_lanes import Lane, LaneMessage

logger = logging.getLogger("orion-hub.interjections")

RPC_WAIT_SEC = 5.0
ACK_WAIT_SEC = 5.0
TRY_EVERY_SEC = 3.0    # the running turn has no mailbox before its motor starts
OFFER_AGAIN_SEC = 20.0    # a later attempt at a durable message starts with an empty one


async def _ask(bus: Any, settings: Any, request: HarnessRunInterjectV1) -> Optional[HarnessRunInterjectResultV1]:
    """The governor's answer, or None when there was none. Asking twice for the same message changes nothing."""
    reply_channel = f"orion:harness:run:interject:result:{uuid.uuid4()}"
    try:
        raw = await bus.rpc_request(
            settings.CHANNEL_HARNESS_RUN_INTERJECT,
            BaseEnvelope(kind="harness.run.interject.v1", correlation_id=str(uuid.uuid4()), reply_to=reply_channel,
                         payload=request.model_dump(mode="json"),
                         source=ServiceRef(name=settings.SERVICE_NAME, version=settings.SERVICE_VERSION, node=settings.NODE_NAME)),
            reply_channel=reply_channel, timeout_sec=RPC_WAIT_SEC)
        decoded = bus.codec.decode(raw.get("data"))
        return HarnessRunInterjectResultV1.model_validate(decoded.envelope.payload) if decoded.ok else None
    except Exception as exc:  # noqa: BLE001 -- the message still has its place in the lane
        logger.warning("interject_not_answered chat=%s message=%s op=%s err=%s", request.chat_correlation_id,
                       request.message_id, request.op, type(exc).__name__)
        return None


async def withdraw(message: LaneMessage, *, bus: Any, settings: Any) -> bool:
    """She took back a message that was offered, or its page went. True: the turn did not read it and will not. False: it has
    read it (its answer covers it), or nobody can say."""
    if not message.asked_to or not message.turn_id:
        return True
    result = await _ask(bus, settings, HarnessRunInterjectV1(
        chat_correlation_id=message.asked_to, op="withdraw", message_id=message.turn_id))
    logger.info("interject_withdrawn chat=%s message=%s in_time=%s reason=%s", message.asked_to, message.turn_id,
                result.accepted if result else None, result.reason if result else "no_answer")
    # not_started: the mailbox is gone, and the turn that had it may have read this.
    return bool(result and result.accepted and result.reason is None)


async def keep_nothing(turn_id: str, *, bus: Any, settings: Any) -> bool:
    """"Don't keep what is said" was pressed while this turn runs, or just before the governor has it. True: the governor knows. An older
    governor refuses the word, and then the record of the run is still stored."""
    result = await _ask(bus, settings, HarnessRunInterjectV1(chat_correlation_id=turn_id, op="keep_nothing", message_id=turn_id))
    return bool(result and result.accepted)


def _answers(running: LaneMessage) -> set:
    """What Orion sent unprompted that the running turn's row says it answers, or that it asked to say."""
    resumed = getattr(running.resume, "client_meta", None) or {}
    return {running.answers_outreach, (running.refused_stamp or {}).get("in_reply_to"), resumed.get("in_reply_to")}


async def offer(message: LaneMessage, words: str, *, lane_of: Callable[[LaneMessage], Optional[Lane]],
                joins: Callable[[LaneMessage, LaneMessage], bool], bus: Any, settings: Any,
                outreach: Optional[Callable[[], Awaitable[Optional[str]]]] = None) -> None:
    """Runs beside the lane while the message waits in it. ``outreach``: the unprompted message of Orion's that this one
    would be stamped as answering."""
    if len(words) > TEXT_MAX_CHARS:
        logger.info("interject_too_long message=%s chars=%s", message.turn_id, len(words))
        return
    lane = lane_of(message)
    if lane is None or lane.current is message:
        return    # its own turn, and nothing to look up
    # Read once, now: something Orion sends later is not what she is answering here.
    answers = await outreach() if outreach is not None else None
    closed: set[str] = set()
    held: set[str] = set()    # turns whose mailbox has had it
    ack_waited = False
    while not (message.closed or message.stopped or message.answered_in):
        lane = lane_of(message)
        if lane is None or lane.current is message:
            return    # its own turn
        if not ack_waited:
            # The turn is told what the quick ack to this message said.
            ack_waited = True
            if message.ack is not None:
                await asyncio.wait({message.ack}, timeout=ACK_WAIT_SEC)
            continue
        target = lane.current
        chat_id = target.correlation_id if target is not None else None
        before = [m for m in lane.waiting if m is not message][:lane.waiting.index(message)]
        # She said the earlier ones first: they are read first, or none of them is.
        if (chat_id and chat_id not in closed and joins(target, message) and all(m.offered_to == chat_id for m in before)
                and (answers is None or answers in _answers(target))):
            message.asked_to = chat_id
            result = await _ask(bus, settings, HarnessRunInterjectV1(
                chat_correlation_id=chat_id, op="put", message_id=str(message.turn_id), message=HarnessInterjectionV1(
                    id=str(message.turn_id), text=words, said_at=message.received_at, ack=message.ack_line)))
            if result is not None:
                if result.accepted and message.offered_to != chat_id:
                    logger.info("interject_offered chat=%s message=%s", chat_id, message.turn_id)
                message.offered_to = chat_id if result.accepted else None
                if result.accepted:
                    held.add(chat_id)
                if result.reason in ("closed", "invalid"):    # it is in no mailbox of that turn's any more
                    closed.add(chat_id)
                    held.discard(chat_id)
                # A turn that had it and is over (not_started) may have read it: its reply, still on its way, says so.
                message.asked_to = chat_id if chat_id in held else None
            else:
                held.add(chat_id)    # the answer got lost, so it may be in there
            if message.stopped or message.closed:    # Stop came, or the page went, while this was on its way
                await withdraw(message, bus=bus, settings=settings)
                return
        await asyncio.sleep(OFFER_AGAIN_SEC if message.offered_to and message.offered_to == chat_id else TRY_EVERY_SEC)


def answered_with(frames: Iterable[Mapping[str, Any]], waiting: Iterable[LaneMessage], *, chat_id: str) -> list[str]:
    """The turn ``chat_id`` has a reply. Mark the messages it read (those that wait, and those whose page went), and return
    the words of every one, in order."""
    read = [m for f in frames if f.get("type") == "final" for m in (f.get("interjections") or []) if isinstance(m, Mapping)]
    ids = {str(m.get("id")) for m in read}
    for message in waiting:
        if message.turn_id in ids:
            message.answered_in = chat_id
            logger.info("interject_answered chat=%s message=%s", chat_id, message.turn_id)
    return [str(m.get("text") or "") for m in read]
