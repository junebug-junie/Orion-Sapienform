"""More than one Hub chat turn at once on one browser socket, one per compute lane.

The socket has one reader. It hands each message to the lane that message will run on ("chat", "agent" or
the deep thinker's route) and goes straight back to reading. Each lane has one worker, so two messages on
the SAME lane still run in order and the second sees the first one's reply. Two messages on different lanes
run side by side.

This module owns the order, the count of unfinished messages, stopping, and what happens when the socket
goes away. What a turn does lives in ``websocket_handler``.

When the page goes away (a refresh, a closed tab), messages still waiting are dropped and running turns
finish and save their reply. That is what happened before lanes existed: nothing read the socket during a
turn, so Hub never saw the close until the turn was over (measured 2026-12-22 on a real uvicorn server).
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Awaitable, Callable, Deque, Dict, List, Optional

from starlette.websockets import WebSocketDisconnect, WebSocketState

from orion.schemas.listener import ListenerV1

logger = logging.getLogger("hub.turn_lanes")

CHAT_LANE = "chat"
STILL_ANSWERING_KEY = "still_answering"
_CLIENT_TURN_ID_MAX = 64


def client_turn_id_of(data: Dict[str, Any]) -> Optional[str]:
    """The page's own name for a message it sent. None from an old page, the car or the game page."""
    value = data.get("client_turn_id")
    return value.strip()[:_CLIENT_TURN_ID_MAX] or None if isinstance(value, str) else None


def lane_for_label(label: Optional[str], *, unified_enabled: bool, parallel_enabled: bool) -> str:
    """The lane an Orion or Agent turn with this model runs on."""
    if not (parallel_enabled and unified_enabled):
        return CHAT_LANE
    try:
        from orion.llm.routes import turn_route_for_model_label
    except ImportError:
        return CHAT_LANE
    return turn_route_for_model_label(label) or CHAT_LANE


def lane_for_message(data: Dict[str, Any], *, unified_enabled: bool, parallel_enabled: bool) -> str:
    """The lane a message runs on. Only Orion and Agent turns can leave "chat"; everything else (quick,
    story, the car, a turn whose model has no lane of its own) keeps the order it always had."""
    mode = str(data.get("mode") or "").strip().lower()
    if not (parallel_enabled and unified_enabled and mode in ("orion", "agent")):
        return CHAT_LANE
    try:
        from orion.hub.turn_orchestrator import _resolve_fcc_model_label
    except ImportError:
        # The turn itself reports this import failure to the page (websocket_handler, phase "import").
        return CHAT_LANE
    return lane_for_label(_resolve_fcc_model_label(data, mode), unified_enabled=True, parallel_enabled=True)


@dataclass(eq=False)
class LaneMessage:
    data: Dict[str, Any]
    client_turn_id: Optional[str] = None
    correlation_id: Optional[str] = None
    # Her line in the shared history, marked while this turn runs so the other lanes' turns can see it.
    history_item: Optional[Dict[str, Any]] = None
    stopped: bool = False
    closed: bool = False
    # False once it runs in a way Hub cannot end (a Quick or Story turn, or a turn whose reply is already
    # here). Still waiting for its lane, it can always be taken back.
    can_stop: bool = True
    # The unprompted message of Orion's this one is stamped as answering (first_to_answer).
    answers_outreach: Optional[str] = None
    # What this turn's saved row will say it answers. The turn holds this same dict, so a stamp that is
    # handed over while it runs still reaches the row.
    reply_stamp: Dict[str, Any] = field(default_factory=dict)
    # The stamp it asked for while an earlier turn held it (first_to_answer).
    refused_stamp: Optional[Dict[str, Any]] = None
    # True once Orion's reply is there.
    answered: bool = False
    # Orion said no to it, with or without words. That is an answer.
    declined: bool = False
    # Orion put it off: no answer yet.
    deferred: bool = False
    # The page went away before it got a turn.
    dropped: bool = False
    # Who hears the reply. Set only by Hub, never from the message itself. None: Juniper alone (orion/schemas/listener.py).
    listener: Optional[ListenerV1] = None
    # From the car, with HUB_LISTENER_FENCE_ENABLED on: Hub's decision about who speaks (scripts/car_door.py CarTurn).
    door: Optional[Any] = None
    # "juniper": she sent it from her page. None: somebody else did, or nobody has said who.
    origin: Optional[str] = "juniper"
    # A first reply is on its way to the page: nothing may confirm hearing after it.
    replied: bool = False
    # When it came off the socket (submit), before any wait for its lane: the saved row's send time.
    received_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    # Set only by Hub: a durable message given back to a page that connected (its ChatOrionTurnBriefV1). Its run exists
    # already, so the lane waits for its end and starts no turn.
    resume: Optional[Any] = None
    # A voice message only: her words being written out, started when it came off the socket and not when its lane is
    # free. Behind a long turn she would otherwise not learn for minutes that she was heard.
    hearing: Optional["asyncio.Task[Any]"] = None
    # The chat id a message gets when it comes in: a voice message when it is heard, a typed one for Orion at once. It becomes ``correlation_id`` when its lane starts it: the
    # cockpit looks for turns that run by that one. Stop knows both.
    turn_id: Optional[str] = None
    # A voice message only: what she said, once it is written out and shown.
    words: Optional[str] = None
    # The quick ack to it (orion/hub/quick_ack.py): the call, and what it said once it is on the page.
    ack: Optional["asyncio.Task[Any]"] = None
    ack_line: Optional[str] = None
    # While it waits (scripts/interjections.py): the running turn whose mailbox it may be in (set before asking, as the answer
    # can get lost), the one that said yes to it, and the turn whose reply answers it.
    asked_to: Optional[str] = None
    offered_to: Optional[str] = None
    answered_in: Optional[str] = None

    @property
    def ended_without_reply(self) -> Optional[str]:
        """How it ended when Orion gave no real answer to it, as chat_autopilot_line.turn_end. None: it was answered."""
        if self.declined:
            return "declined"
        if self.answered or self.answered_in:
            return None
        return "dropped" if self.dropped else "stopped" if self.stopped else "deferred" if self.deferred else "failed"


@dataclass(eq=False)
class Lane:
    name: str
    active_turn: Dict[str, Optional[str]] = field(default_factory=lambda: {"correlation_id": None, "kind": None})
    current: Optional[LaneMessage] = None
    waiting: Deque[LaneMessage] = field(default_factory=deque)
    # The page went while these waited, and the running turn may have read them. Its reply says so (_drop_waiting).
    gone: List[LaneMessage] = field(default_factory=list)
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    task: Optional[asyncio.Task] = None


class _AnyTurn:
    """Read-only stand-in for one ``active_turn`` dict: whichever turn of the connection is running."""

    def __init__(self, lanes: "ConnectionLanes") -> None:
        self._lanes = lanes

    def get(self, key: str, default: Any = None) -> Any:
        for lane in self._lanes.lanes.values():
            if lane.active_turn.get("correlation_id"):
                return lane.active_turn.get(key, default)
        return default


class ConnectionLanes:
    def __init__(
        self,
        *,
        run_lane: Callable[[Lane], Awaitable[None]],
        send: Callable[[Dict[str, Any]], Awaitable[Any]],
        on_crash: Callable[[Lane, Exception], Awaitable[None]],
        on_idle: Callable[[], None],
        on_drop: Optional[Callable[[LaneMessage], None]] = None,
        on_end: Optional[Callable[[LaneMessage], None]] = None,
        take_back: Optional[Callable[[LaneMessage], Awaitable[bool]]] = None,
    ) -> None:
        self._run_lane = run_lane
        self._send = send
        self._on_crash = on_crash
        self._on_idle = on_idle
        self._on_drop = on_drop
        # Called for every message that is over, before its page is told, also for one that was dropped.
        self._on_end = on_end
        # Takes a message out of the running turn's mailbox. True: that turn did not read it, and will not.
        self._take_back = take_back
        self._unfinished = 0
        self._closed = False
        self.lanes: Dict[str, Lane] = {}
        # The connection's own conversation (websocket_handler sets it).
        self.history: List[Dict[str, Any]] = []
        self.any_turn = _AnyTurn(self)

    @property
    def idle(self) -> bool:
        return self._unfinished == 0

    def being_answered(self, session_id: Any) -> List[Dict[str, Any]]:
        """Her messages in this thread that a turn is answering now, as other turns see them. Also one given back to the page."""
        running = [lane.current for lane in self.lanes.values() if lane.current is not None]
        return [dict(m.history_item) for m in running
                if m.history_item is not None and m.history_item.get(STILL_ANSWERING_KEY) and m.data.get("session_id") == session_id]

    def maybe_read(self, session_id: Any) -> List[Dict[str, Any]]:
        """Her messages in this thread that a running turn was offered and may have read: that turn's reply says so.
        ``waiting``: Hub has not seen yet that its page went, so it can still get a turn of its own."""
        return [{"client_turn_id": m.client_turn_id, "correlation_id": m.turn_id, "running": m.asked_to, "waiting": waits}
                for lane in self.lanes.values() for messages, waits in ((lane.waiting, True), (lane.gone, False)) for m in messages
                if self._running_may_answer(lane, m) and not m.answered_in and m.data.get("session_id") == session_id]

    @staticmethod
    def _running_may_answer(lane: Lane, message: LaneMessage) -> bool:
        """The turn it was offered to is the one that runs. Of one that is over, everybody knows what it answered."""
        return bool(message.asked_to and lane.current is not None and lane.current.correlation_id == message.asked_to)

    @staticmethod
    def _stop_writing_out(message: LaneMessage) -> None:
        """Nobody will read these words, and her next clip waits for this one to be written out."""
        if message.hearing is not None and not message.hearing.done():
            message.hearing.cancel()

    def holds(self, correlation_id: str) -> bool:
        """This connection already runs that message, or has it waiting."""
        return any(message is not None and message.correlation_id == correlation_id
                   for lane in self.lanes.values() for message in [lane.current, *lane.waiting])

    def submit(self, lane_name: str, data: Dict[str, Any], *, can_stop: bool = True, resume: Any = None) -> LaneMessage:
        lane = self.lanes.get(lane_name)
        if lane is None:
            lane = self.lanes[lane_name] = Lane(lane_name)
        message = LaneMessage(
            data=data, client_turn_id=client_turn_id_of(data), can_stop=can_stop, resume=resume,
            # A resumed message has its id already, so Stop finds it while it waits for its lane.
            correlation_id=resume.chat_correlation_id if resume is not None else None)
        self._unfinished += 1
        lane.waiting.append(message)
        lane.wake.set()
        if lane.task is None:
            lane.task = asyncio.create_task(self._work(lane), name=f"hub-lane-{lane.name}")
        return message

    async def tell(self, frame: Dict[str, Any]) -> Any:
        """Send this page one frame that belongs to no turn of its own."""
        return await self._send(frame)

    async def messages(self, lane: Lane) -> AsyncIterator[LaneMessage]:
        """The lane's messages in order. Asking for the next one finishes the last one, so every way out
        of a turn (a reply, an early exit, a crash) closes it here and nowhere else."""
        while True:
            if lane.current is not None:
                message, lane.current = lane.current, None
                await self._finish(lane, message)
            while not lane.waiting:
                if self._closed:
                    return
                lane.wake.clear()
                await lane.wake.wait()
            lane.current = lane.waiting.popleft()
            yield lane.current

    def first_to_answer(self, message: LaneMessage, stamp: Dict[str, Any]) -> Dict[str, Any]:
        """Only one of her messages is the answer to something Orion sent unprompted. The database shows
        that it was answered only once that turn is over, so while it runs, a message on another lane would
        be saved as the answer too. If the first one ends without a reply, the stamp goes to the next one
        that is still running (_hand_over_stamp)."""
        target = stamp.get("in_reply_to")
        if target and any(
            lane.current is not None and lane.current is not message and lane.current.answers_outreach == target
            for lane in self.lanes.values()
        ):
            message.refused_stamp = dict(stamp)
            return message.reply_stamp
        message.answers_outreach = target
        message.reply_stamp.update(stamp)
        return message.reply_stamp

    def _hand_over_stamp(self, message: LaneMessage) -> None:
        """Her first answer was stopped or failed, so it is saved nowhere. One turn at a time, her next
        message would have been stamped instead; side by side it is already running without the stamp."""
        target = message.answers_outreach
        if not target or message.answered:
            return
        heirs = [
            lane.current for lane in self.lanes.values()
            if lane.current is not None and not lane.current.stopped and not lane.current.answered
            and (lane.current.refused_stamp or {}).get("in_reply_to") == target
        ]
        if heirs:
            heir = min(heirs, key=lambda m: str((m.history_item or {}).get("ts") or ""))
            heir.answers_outreach, stamp, heir.refused_stamp = target, heir.refused_stamp, None
            heir.reply_stamp.update(stamp or {})
            logger.info("hub_lane_reply_stamp_moved from=%s to=%s", message.correlation_id, heir.correlation_id)

    async def stop(
        self,
        cancel: Callable[[str, str], Awaitable[None]],
        *,
        correlation_id: Optional[str] = None,
        client_turn_id: Optional[str] = None,
    ) -> List[LaneMessage]:
        """Stop one turn by either id, or every turn of this connection when neither is given. A message
        still waiting never starts. Returns only what was really stopped."""

        def wanted(message: LaneMessage) -> bool:
            if not correlation_id and not client_turn_id:
                return True
            return bool(
                (correlation_id and correlation_id in (message.correlation_id, message.turn_id))
                or (client_turn_id and message.client_turn_id == client_turn_id)
            )

        stopped: List[LaneMessage] = []
        for lane in list(self.lanes.values()):
            # The waiting ones first, so stopping the running turn cannot start the next one.
            for message in [m for m in lane.waiting if wanted(m)]:
                lane.waiting.remove(message)
                message.stopped = True
                stopped.append(message)
            if lane.current is not None and lane.current.can_stop and wanted(lane.current):
                lane.current.stopped = True
                stopped.append(lane.current)
        for message in stopped:
            running = next((lane for lane in self.lanes.values() if lane.current is message), None)
            if running is None:
                self._stop_writing_out(message)
                await self._finish(None, message)
            elif running.active_turn.get("correlation_id"):
                await cancel(str(running.active_turn["correlation_id"]), str(running.active_turn.get("kind") or "orion"))
        return stopped

    async def close(self) -> None:
        """The page is gone: drop what has not started, let what is running finish."""
        self._closed = True
        taking_back = []
        for lane in self.lanes.values():
            dropped = self._drop_waiting(lane, running_may_answer=True)
            taking_back += [self._let_go(lane, message) for message in lane.gone]
            lane.wake.set()
            if dropped or lane.current is not None:
                logger.info(
                    "hub_lane_page_gone lane=%s running_corr=%s waiting_dropped=%d",
                    lane.name, lane.current.correlation_id if lane.current else None, dropped,
                )
        await asyncio.gather(*taking_back, *(lane.task for lane in self.lanes.values() if lane.task), return_exceptions=True)

    def cancel(self) -> None:
        """Hub itself is going down. After ``close`` there is nothing left to cancel."""
        for lane in self.lanes.values():
            self._drop_waiting(lane)  # nothing after close(); a reader cut off without it still leaves its lines
            if lane.task is not None and not lane.task.done():
                lane.task.cancel()

    async def _let_go(self, lane: Lane, message: LaneMessage) -> None:
        """Say now that it gets no answer when the running turn gave it back unread. Else that turn's end says it."""
        try:
            unread = self._take_back is not None and await self._take_back(message)
        except Exception:  # noqa: BLE001
            logger.warning("hub_lane_take_back_failed client_turn_id=%s", message.client_turn_id, exc_info=True)
            return
        if unread and message in lane.gone:
            lane.gone.remove(message)
            self._tell_dropped(message)

    def _ended(self, message: LaneMessage) -> None:
        if self._on_end is None:
            return
        try:
            self._on_end(message)
        except Exception:  # noqa: BLE001
            logger.warning("hub_lane_end_not_noted corr=%s", message.correlation_id, exc_info=True)

    def _tell_dropped(self, message: LaneMessage) -> None:
        message.dropped = True
        self._ended(message)
        if self._on_drop is not None:
            self._on_drop(message)

    def _drop_waiting(self, lane: Lane, *, running_may_answer: bool = False) -> int:
        """Forget the messages that have not started. Each leaves one log line."""
        dropped = len(lane.waiting)
        self._unfinished -= dropped
        for message in lane.waiting:
            if message.resume is not None:
                continue    # its run goes on without this page
            message.closed = True  # its words may still be on their way: nothing is to be confirmed now
            self._stop_writing_out(message)
            if running_may_answer and self._running_may_answer(lane, message):
                lane.gone.append(message)
            else:
                self._tell_dropped(message)
            # A dropped message gets no chat row, so this line is the only trace of it.
            logger.warning(
                "hub_lane_message_dropped lane=%s sid=%s client_turn_id=%s text_head=%r",
                lane.name, message.data.get("session_id"), message.client_turn_id,
                str(next((v for k in ("text_input", "text", "content") if (v := message.data.get(k))), "[voice]"))[:120],
            )
        lane.waiting.clear()
        return dropped

    async def _work(self, lane: Lane) -> None:
        while True:
            try:
                await self._run_lane(lane)
                return
            except Exception as exc:  # noqa: BLE001 -- one turn's failure must not take the other lanes
                logger.error("hub_lane_turn_failed lane=%s err=%s", lane.name, exc, exc_info=True)
                try:
                    await self._on_crash(lane, exc)
                except Exception:  # noqa: BLE001
                    logger.warning("hub_lane_crash_report_failed lane=%s", lane.name, exc_info=True)

    async def _finish(self, lane: Optional[Lane], message: LaneMessage) -> None:
        if message.closed:
            return
        message.closed = True
        if message.history_item is not None:
            message.history_item.pop(STILL_ANSWERING_KEY, None)
        self._hand_over_stamp(message)
        if lane is not None:
            lane.active_turn.update(correlation_id=None, kind=None)
            gone, lane.gone = lane.gone, []
            for dropped in gone:
                if not dropped.answered_in:
                    self._tell_dropped(dropped)
        self._unfinished -= 1
        if self.idle:
            self._on_idle()
        self._ended(message)
        try:
            await self._send(
                {
                    "kind": "turn_closed",
                    "client_turn_id": message.client_turn_id,
                    "correlation_id": message.correlation_id,
                    "stopped": message.stopped,
                    # Another turn read it while it ran and answered it too: this one had no turn.
                    **({"answered_in": message.answered_in} if message.answered_in else {}),
                    # No real answer came to it: the page says so under what was said on autopilot.
                    **({"unanswered": message.ended_without_reply, "message_id": message.correlation_id or message.turn_id}
                       if message.ended_without_reply in ("stopped", "failed", "deferred") else {}),
                }
            )
        except Exception:  # noqa: BLE001 -- a page that left does not need telling
            logger.info("hub_turn_closed_not_sent corr=%s", message.correlation_id)


class TurnSocket:
    """The socket as a running turn sees it. Once the page is gone, frames are dropped and the turn goes
    on to its normal end instead of failing on its last send."""

    def __init__(self, websocket: Any, *, correlation_id: str) -> None:
        self._websocket = websocket
        self._correlation_id = correlation_id
        self._gone = False

    @property
    def open(self) -> bool:
        return not self._gone and self._websocket.client_state == WebSocketState.CONNECTED

    async def send_json(self, payload: Any) -> bool:
        """True when the page took it."""
        if not self._gone and self._websocket.client_state == WebSocketState.CONNECTED:
            try:
                await self._websocket.send_json(payload)
                return True
            except (RuntimeError, WebSocketDisconnect) as exc:
                text = str(exc).lower()
                if isinstance(exc, RuntimeError) and "close" not in text and "disconnect" not in text:
                    raise
        if not self._gone:
            self._gone = True
            logger.info("hub_turn_page_gone corr=%s the turn runs on and saves its reply", self._correlation_id)
        return False
