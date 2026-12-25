"""Hub side of the three-way room: invite Claude, relay what it says.

Hub never spawns `claude` and never holds the Claude credential -- that lives
in `orion-room-companion`, deliberately, because Hub runs as root with SSH
keys, a gh token and the docker socket, all readable by Orion's own FCC turns.
See `services/orion-room-companion/README.md` for why, and for what that
separation does and does not buy.

So this module is only two halves of a bus round-trip:

    invite()  -> publish RoomClaudeRequestV1  on orion:room:claude:request
    _consume  <- consume RoomClaudeUtteranceV1 on orion:room:claude:utterance
                 -> push a frame into every live socket + persist the turn

The socket-injection half is modelled on `endogenous_outreach.py`, which
already solves the same problem (get an unsolicited message into an open
chat) including the busy/idle guards that stop a bubble landing mid-turn.

`invite()` has two callers: the operator route (api_routes.py), reached
from the chat room only by a deliberate act of Juniper's -- clicking "Ask
Claude", or sending a chat-box message that starts with "@claude"
(static/js/claude-address.js) -- and the consult loop (consult_loop.py) for
its own consult:* rooms.

The post-turn auto-invite in websocket_handler.py is GONE -- removed on
Juniper's call because it shipped every private Hub chat turn to Claude to
react to, billed a Claude call per turn (a `[pass]` costs the same tokens as a
reply), and inverted the room: Claude reacting to Orion rather than Orion
choosing to reach out. It was the "Orion inviting Claude itself" scenario this
module originally called v2, and it landed without the budget enforcement that
was supposed to gate it. See the README's phase-2 watchdog section -- still a
design, not code.

`trigger` on the request survives and still licenses `[pass]`, but nothing
produces `trigger="auto"` today. Its next producer is the endogenous
stuck-prior trigger (`orion/autonomy/ask_claude_trigger.py`), which is
read-only until deliberately armed -- Orion reaching out about a specific
claim it could not settle alone, not a firehose of Juniper's conversations.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple
from uuid import NAMESPACE_URL, uuid4, uuid5

from orion.consult.core import consult_id_from_room
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.room_claude import (
    CONTRACTOR_PEER_ROOM_ID,
    RoomClaudeRequestV1,
    RoomClaudeUtteranceV1,
    RoomTranscriptEntryV1,
)

logger = logging.getLogger("orion-hub.room_claude_relay")

# Client dispatches on this, same as OUTREACH_KIND. A distinct kind (rather
# than reusing the outreach one) so the UI can render Claude as its own
# speaker instead of another Orion bubble.
ROOM_CLAUDE_KIND = "room_claude_utterance"
ROOM_CLAUDE_TAG = "room_claude"


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RoomClaudeRelay:
    def __init__(
        self,
        *,
        request_channel: str,
        utterance_channel: str,
        participant_name: str = "Claude",
        service_name: str = "orion-hub",
        service_version: str = "0.1.0",
        node_name: str = "athena",
        enabled: bool = False,
    ) -> None:
        self.request_channel = request_channel
        self.utterance_channel = utterance_channel
        self.participant_name = participant_name
        self.enabled = enabled
        self._service_name = service_name
        self._service_version = service_version
        self._node_name = node_name

        self._bus: Any = None
        self._task: Optional[asyncio.Task] = None
        self._connections: Dict[str, Dict[str, Any]] = {}
        # request_id -> the session that asked, so a reply lands back in the
        # conversation it belongs to rather than being broadcast blindly.
        self._pending: Dict[str, Dict[str, Any]] = {}
        # Consult rooms (room_id "consult:<id>") belong to the consult loop, not a
        # chat session: their replies go to this handler instead (scripts/consult_loop.py).
        self.consult_handler: Optional[Callable[[RoomClaudeUtteranceV1], Awaitable[None]]] = None
        self._consult_tasks: Set[asyncio.Task] = set()

    def connections(self) -> Dict[str, Dict[str, Any]]:
        """Live chat sockets (connection_id -> {"queue", "session_id"}), for a broadcast."""
        return self._connections

    # -- connection registry (called from websocket_handler) ---------------

    def register_connection(self, connection_id: str, queue: asyncio.Queue) -> None:
        self._connections[connection_id] = {"queue": queue, "session_id": None}

    def unregister_connection(self, connection_id: str) -> None:
        self._connections.pop(connection_id, None)

    def note_session(self, connection_id: str, session_id: Optional[str]) -> None:
        entry = self._connections.get(connection_id)
        if entry is not None and session_id:
            entry["session_id"] = session_id

    # -- lifecycle ---------------------------------------------------------

    async def start(self, bus: Any) -> None:
        self._bus = bus
        if not self.enabled:
            logger.info("room_claude_relay_disabled")
            return
        self._task = asyncio.create_task(self._consume_loop())
        logger.info(
            "room_claude_relay_started request=%s utterance=%s",
            self.request_channel, self.utterance_channel,
        )

    async def stop(self) -> None:
        for task in list(self._consult_tasks):
            task.cancel()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None

    # -- outbound: invite --------------------------------------------------

    async def invite(
        self,
        *,
        prompt: str,
        invited_by: str,
        session_id: Optional[str],
        room_id: str,
        correlation_id: Optional[str] = None,
        transcript: Optional[List[Dict[str, Any]]] = None,
        social_memory_summary: Optional[Dict[str, Any]] = None,
        trigger: str = "manual",
        connection_id: Optional[str] = None,
        hub_index: Optional[str] = None,
        transcript_note: Optional[str] = None,
    ) -> RoomClaudeRequestV1:
        """Ask the companion for one Claude turn. Returns the request so the
        caller can correlate; the reply arrives asynchronously on the bus.

        ``connection_id``, when the caller has one, pins the reply to that
        exact socket -- see `_push` for why session_id alone is not reliable
        scoping.
        """
        entries: List[RoomTranscriptEntryV1] = []
        for raw in transcript or []:
            try:
                entries.append(RoomTranscriptEntryV1.model_validate(raw))
            except Exception:
                # One malformed history line must not cost the whole invite --
                # the transcript is first-turn seeding, not the memory itself.
                logger.debug("room_claude_relay_bad_transcript_entry", exc_info=True)

        request = RoomClaudeRequestV1(
            room_id=room_id,
            session_id=session_id,
            invited_by=invited_by,
            correlation_id=correlation_id or str(uuid4()),
            prompt=prompt,
            trigger="auto" if trigger == "auto" else "manual",
            transcript=entries,
            social_memory_summary=social_memory_summary or {},
            hub_index=hub_index,
            transcript_note=transcript_note,
        )
        self._pending[request.request_id] = {
            "session_id": session_id,
            "connection_id": connection_id,
            "invited_at": _utcnow_iso(),
            # Kept so the stored reply row also holds what asked for it (open
            # question 11): Orion can read the side exchange, Claude's next
            # session can see its own earlier exchanges in context.
            "prompt": prompt,
            "invited_by": invited_by,
        }
        await self._publish(self.request_channel, "room.claude.request.v1", request)
        logger.info(
            "room_claude_invite room=%s request=%s session=%s by=%s trigger=%s",
            request.room_id, request.request_id, session_id, invited_by, request.trigger,
        )
        return request

    # -- inbound: relay ----------------------------------------------------

    async def _consume_loop(self) -> None:
        while True:
            try:
                async with self._bus.subscribe(self.utterance_channel) as pubsub:
                    async for msg in self._bus.iter_messages(pubsub):
                        try:
                            raw = msg.get("data")
                            body = json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
                        except Exception:
                            logger.warning("room_claude_relay_bad_envelope")
                            continue
                        try:
                            await self._handle_utterance(body)
                        except Exception:
                            logger.exception("room_claude_relay_handle_failed")
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                # A dropped bus connection must not silently end the room.
                logger.warning("room_claude_relay_subscribe_failed err=%s; retrying in 5s", exc)
                await asyncio.sleep(5)

    async def _handle_utterance(self, body: Any) -> None:
        # A malformed envelope can parse to a bare string or list, not just a
        # wrong-shaped dict -- guard the type before reaching for .get().
        if not isinstance(body, dict):
            logger.warning("room_claude_relay_non_dict_envelope type=%s", type(body).__name__)
            return
        payload = body.get("payload") if isinstance(body.get("payload"), dict) else body
        try:
            utterance = RoomClaudeUtteranceV1.model_validate(payload)
        except Exception:
            logger.warning("room_claude_relay_bad_utterance_payload")
            return

        pending = self._pending.pop(utterance.request_id, None)
        if consult_id_from_room(utterance.room_id) is not None:
            # Never blocks this loop: an Orion consult turn after it can take minutes.
            if self.consult_handler is not None:
                task = asyncio.create_task(self.consult_handler(utterance))
                self._consult_tasks.add(task)
                task.add_done_callback(self._consult_tasks.discard)
            else:
                logger.warning("room_claude_relay_consult_unhandled room=%s", utterance.room_id)
            return
        session_id = utterance.session_id or (pending or {}).get("session_id")
        target_connection_id = (pending or {}).get("connection_id")

        if not utterance.ok:
            # A failed turn is surfaced, not swallowed. Silence here is
            # indistinguishable from Claude choosing not to speak, which is
            # exactly what makes an outage invisible.
            logger.warning(
                "room_claude_relay_turn_failed request=%s error=%s",
                utterance.request_id, utterance.error,
            )
            self._push(
                text=f"[Claude could not reply: {utterance.error or 'unknown error'}]",
                utterance=utterance,
                session_id=session_id,
                connection_id=target_connection_id,
                ok=False,
            )
            return

        if utterance.passed:
            # Claude chose silence. No bubble and no stored turn -- but the
            # cost is logged, because a pass is billed exactly like speech and
            # hiding it would understate real spend.
            logger.info(
                "room_claude_relay_pass request=%s cost_usd=%.6f (no bubble)",
                utterance.request_id, utterance.cost_usd,
            )
            # A FRAME IS STILL PUSHED, with empty text. This used to `return`
            # here, which left the UI wedged: app.js clears the "thinking..."
            # chip and re-enables the Ask Claude button ONLY on a
            # `room_claude_utterance` frame, so a pass left the chip spinning
            # and the button disabled until a page reload. Masked while the
            # per-turn auto-invite existed (passes there had no button to
            # unstick and were invisible by design); the button is now the only
            # path, and it becomes guaranteed once the endogenous trigger --
            # where passing is the EXPECTED outcome -- starts carrying a
            # connection_id. Review finding.
            #
            # Empty `llm_response` is exactly right on the client: it clears
            # the chip before its own `if (claudeText)` guard, so nothing is
            # appended. No client change needed.
            self._push(
                text="", utterance=utterance, session_id=session_id,
                connection_id=target_connection_id, ok=True, passed=True,
            )
            return

        logger.info(
            "room_claude_relay_utterance request=%s model=%s cost_usd=%.6f chars=%d",
            utterance.request_id, utterance.model, utterance.cost_usd, len(utterance.text),
        )
        self._push(
            text=utterance.text, utterance=utterance, session_id=session_id,
            connection_id=target_connection_id, ok=True,
        )
        await self._publish_history(utterance, session_id=session_id, pending=pending)

    def _push(
        self,
        *,
        text: str,
        utterance: RoomClaudeUtteranceV1,
        session_id: Optional[str],
        connection_id: Optional[str],
        ok: bool,
        passed: bool = False,
    ) -> None:
        """Fan out to live sockets.

        Deliberately omits `state` and the recall/routing debug keys, same as
        endogenous_outreach: a Claude bubble must not stomp the panels showing
        the last real Orion turn.

        Scoping is a real fallback chain, most to least precise -- a Claude
        turn takes real wall-clock time (that's why duration_ms is tracked),
        so the socket a connection_id pins to can legitimately be gone by the
        time the reply lands (e.g. a page refresh mid-turn):
          1. `connection_id` from the invite, when the caller had one AND a
             live connection still has it -- pins to that exact socket.
          2. falls back to an exact, both-sides-set `session_id` match if (1)
             matched nothing -- covers a reconnect that kept the same
             session_id, which is the common case (session_id is persisted
             client-side and resent on reconnect).
          3. neither matches anything: drop rather than guess. The old code's
             ``if session_id and entry.get("session_id") and ...`` short-
             circuited to False (no skip) whenever either side was falsy --
             a session_id-less invite (a brand-new tab with no session yet)
             broadcast to every open connection, sockets that hadn't reported
             a session included. A room is a conversation, not a broadcast.
        """
        frame = {
            "kind": ROOM_CLAUDE_KIND,
            "speaker": utterance.responder.participant_name or self.participant_name,
            "speaker_kind": utterance.responder.participant_kind,
            "llm_response": text,
            "ok": ok,
            # True means Claude deliberately said nothing, as distinct from an
            # empty reply or a failure. The client does not branch on it (an
            # empty `llm_response` already suppresses the bubble), but a frame
            # that carries no reason for being empty is unreadable in a browser
            # console or a future consumer.
            "passed": passed,
            "correlation_id": utterance.correlation_id,
            "request_id": utterance.request_id,
            "message_id": utterance.utterance_id,
            "session_id": session_id,
            "model": utterance.model,
            "cost_usd": utterance.cost_usd,
            "duration_ms": utterance.duration_ms,
        }
        targets: List[Tuple[str, Dict[str, Any]]] = []
        if connection_id:
            targets = [
                (cid, entry) for cid, entry in self._connections.items() if cid == connection_id
            ]
        if not targets and session_id:
            targets = [
                (cid, entry)
                for cid, entry in self._connections.items()
                if entry.get("session_id") == session_id
            ]
        if not targets:
            logger.warning(
                "room_claude_relay_push_unscoped request=%s connection=%s session=%s"
                " -- dropping, not broadcasting",
                utterance.request_id, connection_id, session_id,
            )
            return
        for entry_connection_id, entry in targets:
            queue = entry.get("queue")
            if queue is None:
                continue
            try:
                queue.put_nowait(dict(frame))
            except asyncio.QueueFull:
                logger.warning("room_claude_relay_queue_full connection=%s", entry_connection_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "room_claude_relay_push_failed connection=%s err=%s", entry_connection_id, exc
                )

    async def _publish_history(
        self,
        utterance: RoomClaudeUtteranceV1,
        *,
        session_id: Optional[str],
        pending: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist Claude's turn with the responder identity attached.

        `external_responder` is the field this feature adds: every stored room
        turn until now named who spoke *to* Orion and assumed Orion answered,
        which cannot express a third participant replying directly.

        The prompt that asked for the reply (2026-11-12, open question 11) goes
        in ``client_meta.room_claude.prompt``, NOT in the row's ``prompt``
        column. That column is what makes a row a Juniper turn everywhere
        else: orion-sql-writer's ``_memory_turn_initiator`` turns any row with
        a prompt into memory, and every reader of chat_history_log treats it as
        something Juniper said to Orion. A side exchange with Claude is neither.

        A reply to Orion's own help request arrives with the help id as its correlation id. Orion writes that
        id as free text, and the envelope takes only a UUID, so every such reply was dropped here (issue
        #5685). It gets an id made from its request instead, and the help id is kept in
        ``client_meta.room_claude.help_id``. Made from the request and not from the help id, so two
        requests with one help id stay apart, and a help id that is a real turn's id never joins that turn.
        orion-sql-writer keeps these replies in ``chat_message`` only.
        """
        prompt = str((pending or {}).get("prompt") or "").strip()
        invited_by = str((pending or {}).get("invited_by") or "").strip()
        correlation_id, help_id = utterance.correlation_id, ""
        if utterance.room_id == CONTRACTOR_PEER_ROOM_ID:
            help_id = str(utterance.correlation_id or "").strip()
            correlation_id = str(uuid5(NAMESPACE_URL, f"orion:room-claude:{utterance.request_id}"))
        try:
            from scripts.chat_history import build_chat_history_envelope, publish_chat_history

            env = build_chat_history_envelope(
                content=utterance.text,
                role="assistant",
                session_id=session_id,
                correlation_id=correlation_id,
                speaker=utterance.responder.participant_name or self.participant_name,
                model=utterance.model,
                tags=[ROOM_CLAUDE_TAG],
                message_id=utterance.utterance_id,
                client_meta={
                    "external_responder": utterance.responder.model_dump(mode="json"),
                    "external_room": {"platform": utterance.platform, "room_id": utterance.room_id},
                    "room_claude": {
                        "request_id": utterance.request_id,
                        "claude_session_id": utterance.claude_session_id,
                        "cost_usd": utterance.cost_usd,
                        "duration_ms": utterance.duration_ms,
                        **({"prompt": prompt} if prompt else {}),
                        **({"invited_by": invited_by} if invited_by else {}),
                        **({"help_id": help_id} if help_id else {}),
                    },
                },
            )
            await publish_chat_history(self._bus, [env])
        except Exception as exc:  # noqa: BLE001
            logger.warning("room_claude_relay_history_failed request=%s err=%s", utterance.request_id, exc)

    # -- plumbing ----------------------------------------------------------

    async def _publish(self, channel: str, kind: str, payload: Any) -> None:
        if self._bus is None or not getattr(self._bus, "enabled", False):
            logger.warning("room_claude_relay_bus_unavailable channel=%s", channel)
            return
        envelope = BaseEnvelope(
            kind=kind,
            source=ServiceRef(
                name=self._service_name, version=self._service_version, node=self._node_name
            ),
            payload=payload.model_dump(mode="json") if hasattr(payload, "model_dump") else payload,
        )
        await self._bus.publish(channel, envelope)
