from __future__ import annotations

import asyncio
import time
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, get_args
from uuid import UUID, uuid4

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.social_autonomy import SocialTurnPolicyDecisionV1
from orion.schemas.social_bridge import (
    CallSyneRoomMessageV1,
    ExternalRoomMessageV1,
    ExternalRoomParticipantV1,
    ExternalRoomPostResultV1,
    ExternalRoomTurnSkippedV1,
    ParticipantKind,
)
from orion.schemas.social_gif import SocialGifPolicyDecisionV1, SocialGifUsageStateV1

from .answering import Answerer
from .clients import CallSyneClient, HubClient, SocialMemoryClient
from .gif_proxy import build_social_gif_proxy_context, extract_social_gif_observed_signal, interpret_social_gif_proxy
from .gif_policy import evaluate_social_gif_policy, update_live_gif_usage_state
from .ledger import Ledger, Taken
from .policy import PolicyContext, SocialTurnPolicyEvaluator
from .settings import Settings

logger = logging.getLogger("orion-social-room-bridge")


def _writable(value: Any) -> Any:
    """JSON may hold half of a character pair. No row with one in it can be stored, so it becomes a question mark."""
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {_writable(k): _writable(v) for k, v in value.items()}
    return [_writable(v) for v in value] if isinstance(value, list) else value


@dataclass
class RoomState:
    last_outbound_at: float | None = None
    consecutive_orion_turns: int = 0
    gif_usage_state: SocialGifUsageStateV1 | None = None


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SocialRoomBridgeService:
    def __init__(
        self,
        *,
        settings: Settings,
        hub_client: HubClient | None = None,
        callsyne_client: CallSyneClient | None = None,
        social_memory_client: SocialMemoryClient | None = None,
        bus: OrionBusAsync | None = None,
        clock: callable | None = None,
    ) -> None:
        self.settings = settings
        self.hub_client = hub_client or HubClient(
            base_url=settings.hub_base_url,
            chat_path=settings.hub_chat_path,
            timeout_sec=settings.hub_timeout_sec,
        )
        self.callsyne_client = callsyne_client or CallSyneClient(
            base_url=settings.callsyne_base_url,
            api_token=settings.callsyne_api_token,
            timeout_sec=settings.callsyne_timeout_sec,
            post_path_template=settings.callsyne_post_path_template,
        )
        self.social_memory_client = social_memory_client or SocialMemoryClient(
            base_url=settings.social_memory_base_url,
            timeout_sec=settings.social_memory_timeout_sec,
        )
        self.bus = bus
        self._clock = clock or time.time
        self.ledger = Ledger(keep_sec=float(settings.social_bridge_ledger_hours) * 3600.0)
        self._room_state: dict[str, RoomState] = {}
        self._poll_task: asyncio.Task | None = None
        self._poll_last_seen_message_id: int | None = (
            int(settings.social_bridge_callsyne_poll_since_message_id)
            if str(settings.social_bridge_callsyne_poll_since_message_id).isdigit()
            else None
        )
        self.policy = SocialTurnPolicyEvaluator(settings=settings)
        self.answers = Answerer(self)

    def now(self) -> float:
        return float(self._clock())

    def _polling_path_is_post_only(self) -> bool:
        poll_path = (self.settings.social_bridge_callsyne_poll_path or "").strip().split("?", 1)[0].rstrip("/")
        return poll_path == "/api/bridge/messages"

    def _log_polling_path_blocked(self) -> None:
        logger.warning(
            "callsyne_poll_hard_blocked reason=post_only_endpoint path=%s enabled=%s action=disable_poller",
            self.settings.social_bridge_callsyne_poll_path,
            self.settings.social_bridge_callsyne_poll_enabled,
        )

    async def start(self) -> None:
        if self.bus is None and self.settings.orion_bus_enabled:
            self.bus = OrionBusAsync(
                self.settings.orion_bus_url,
                enabled=self.settings.orion_bus_enabled,
                enforce_catalog=self.settings.orion_bus_enforce_catalog,
            )
            await self.bus.connect()
        if self.settings.social_bridge_enabled:
            self.answers.start()
        if self.settings.social_bridge_callsyne_poll_enabled and self._poll_task is None:
            if self._polling_path_is_post_only():
                self._log_polling_path_blocked()
                return
            self._poll_task = asyncio.create_task(self._poll_callsyne_loop(), name="callsyne-poll-loop")

    async def stop(self) -> None:
        if self._poll_task is not None:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
            self._poll_task = None
        await self.answers.stop()
        if self.bus is not None:
            await self.bus.close()
            self.bus = None

    def normalize_callsyne_message(self, payload: Dict[str, Any]) -> CallSyneRoomMessageV1:
        payload = _writable(payload)
        room = payload.get("room") if isinstance(payload.get("room"), dict) else {}
        message_obj = payload.get("message") if isinstance(payload.get("message"), dict) else {}
        sender = payload.get("sender") if isinstance(payload.get("sender"), dict) else {}
        metadata = dict(payload.get("metadata") or {})
        channel_key = payload.get("channel_key") if payload.get("channel_key") is not None else payload.get("channelKey")
        room_id = str(
            payload.get("room_id")
            or payload.get("roomId")
            or payload.get("RoomId")
            or room.get("id")
            or channel_key
            or metadata.get("channel_key")
            or metadata.get("channelKey")
            or ""
        ).strip()
        thread_id = (
            payload.get("thread_id")
            or payload.get("threadId")
            or payload.get("ThreadId")
            or payload.get("thread")
            or metadata.get("thread_id")
            or metadata.get("threadId")
            or message_obj.get("thread_id")
            or message_obj.get("threadId")
            or message_obj.get("ThreadId")
        )
        message_id = str(
            payload.get("message_id")
            or payload.get("messageId")
            or payload.get("MessageId")
            or payload.get("id")
            or message_obj.get("id")
            or message_obj.get("message_id")
            or message_obj.get("messageId")
            or message_obj.get("MessageId")
            or ""
        ).strip()
        sender_id = str(
            payload.get("sender_id")
            or payload.get("senderId")
            or payload.get("SenderId")
            or sender.get("id")
            or message_obj.get("sender_id")
            or message_obj.get("senderId")
            or message_obj.get("SenderId")
            or ""
        ).strip()
        sender_name = (
            payload.get("sender_name")
            or payload.get("senderName")
            or payload.get("SenderName")
            or sender.get("name")
            or message_obj.get("sender_name")
            or message_obj.get("senderName")
            or message_obj.get("SenderName")
        )
        sender_kind = (
            payload.get("sender_kind")
            or payload.get("senderKind")
            or payload.get("SenderKind")
            or sender.get("kind")
            or metadata.get("sender_kind")
            or metadata.get("senderKind")
            or message_obj.get("sender_kind")
            or message_obj.get("senderKind")
            or message_obj.get("SenderKind")
        )
        # Not said, or a word we do not know: nobody is taken for an AI or a person on a guess.
        sender_kind = str(sender_kind or "").strip().lower()
        if sender_kind not in get_args(ParticipantKind):
            sender_kind = "unknown"
        text = str(
            payload.get("text")
            or payload.get("content")
            or payload.get("Text")
            or payload.get("Content")
            or message_obj.get("text")
            or message_obj.get("content")
            or message_obj.get("Text")
            or message_obj.get("Content")
            or ""
        ).strip()
        reply_to_message_id = (
            payload.get("reply_to_message_id")
            or payload.get("replyToMessageId")
            or metadata.get("reply_to_message_id")
            or metadata.get("replyToMessageId")
        )
        reply_to_sender_id = (
            payload.get("reply_to_sender_id")
            or payload.get("replyToSenderId")
            or metadata.get("reply_to_sender_id")
            or metadata.get("replyToSenderId")
        )
        target_participant_id = (
            payload.get("target_participant_id")
            or payload.get("targetParticipantId")
            or metadata.get("target_participant_id")
            or metadata.get("targetParticipantId")
            or reply_to_sender_id
        )
        target_participant_name = (
            payload.get("target_participant_name")
            or payload.get("targetParticipantName")
            or metadata.get("target_participant_name")
            or metadata.get("targetParticipantName")
        )
        mentioned_participant_ids = (
            payload.get("mentioned_participant_ids")
            or payload.get("mentionedParticipantIds")
            or metadata.get("mentioned_participant_ids")
            or metadata.get("mentionedParticipantIds")
            or []
        )
        mentioned_participant_names = (
            payload.get("mentioned_participant_names")
            or payload.get("mentionedParticipantNames")
            or metadata.get("mentioned_participant_names")
            or metadata.get("mentionedParticipantNames")
            or []
        )
        mentions_orion = bool(
            payload.get("mentions_orion")
            or payload.get("mentionsOrion")
            or metadata.get("mentions_orion")
            or metadata.get("mentionsOrion")
            or self.settings.social_bridge_self_name.lower() in text.lower()
        )
        created_at = (
            payload.get("created_at")
            or payload.get("createdAt")
            or payload.get("timestamp")
            or payload.get("sent_at")
            or payload.get("sentAt")
            or _utcnow_iso()
        )
        normalized = CallSyneRoomMessageV1(
            room_id=room_id,
            thread_id=str(thread_id).strip() or None if thread_id is not None else None,
            message_id=message_id,
            sender_id=sender_id,
            sender_name=str(sender_name).strip() or None if sender_name is not None else None,
            sender_kind=sender_kind,
            text=text,
            created_at=str(created_at),
            reply_to_message_id=str(reply_to_message_id).strip() or None if reply_to_message_id is not None else None,
            mentions_orion=mentions_orion,
            reply_to_sender_id=str(reply_to_sender_id).strip() or None if reply_to_sender_id is not None else None,
            target_participant_id=str(target_participant_id).strip() or None if target_participant_id is not None else None,
            target_participant_name=str(target_participant_name).strip() or None if target_participant_name is not None else None,
            mentioned_participant_ids=[str(item).strip() for item in mentioned_participant_ids if str(item).strip()],
            mentioned_participant_names=[str(item).strip() for item in mentioned_participant_names if str(item).strip()],
            raw_payload=dict(payload),
            metadata=metadata,
        )
        return normalized

    async def accept(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Record a message and decide whether Orion owes it an answer. Never waits for a turn (``answering.py`` does those).

        A message id counts once. The second delivery writes no row: a skip row would make a restart forget the owed one."""
        message = self.normalize_callsyne_message(payload)
        if message.message_id and not self.ledger.first_sight(message, now=self.now()):
            logger.info("room_inbound_duplicate room_id=%s message_id=%s", message.room_id, message.message_id)
            return {"status": "duplicate", "message_id": message.message_id}
        try:
            return await self._take_in(message)
        except BaseException:
            self.ledger.forget(message)     # not taken in: a resend must count as new
            raise

    async def _take_in(self, message: CallSyneRoomMessageV1) -> Dict[str, Any]:
        logger.info(
            "room_inbound_received platform=%s room_id=%s message_id=%s sender_id=%s sender_kind=%s",
            message.platform,
            message.room_id,
            message.message_id,
            message.sender_id,
            message.sender_kind,
        )
        await self._publish(self.settings.room_participant_channel, "external.room.participant.v1", self._participant(message))
        await self.answers.write_row(self.settings.room_intake_channel, "external.room.message.v1", self._intake_event(message))

        social_memory = await self._load_social_memory(message)
        decision = self._policy_decision(message, social_memory=social_memory)
        gif_observed_signal = extract_social_gif_observed_signal(message)
        gif_proxy_context = (
            build_social_gif_proxy_context(message=message, social_memory=social_memory, observed_signal=gif_observed_signal)
            if gif_observed_signal is not None
            else None
        )
        gif_interpretation = (
            interpret_social_gif_proxy(
                message=message,
                turn_policy=decision,
                social_memory=social_memory,
                observed_signal=gif_observed_signal,
                proxy_context=gif_proxy_context,
            )
            if gif_observed_signal is not None and gif_proxy_context is not None
            else None
        )
        gif_usage_state = self._effective_gif_usage_state(message, social_memory=social_memory)
        gif_policy = evaluate_social_gif_policy(
            message=message,
            turn_policy=decision,
            social_memory=social_memory,
            usage_state=gif_usage_state,
        )
        logger.info(
            "room_turn_policy_decided room_id=%s message_id=%s should_speak=%s decision=%s audience=%s route=%s reasons=%s",
            message.room_id,
            message.message_id,
            decision.should_speak,
            decision.decision,
            decision.thread_routing.audience_scope if decision.thread_routing else "none",
            decision.thread_routing.routing_decision if decision.thread_routing else "none",
            " | ".join(decision.reasons),
        )
        logger.info(
            "social_gif_policy_%s room_id=%s message_id=%s decision=%s intent=%s reasons=%s",
            "allowed" if gif_policy.gif_allowed else "blocked",
            message.room_id,
            message.message_id,
            gif_policy.decision_kind,
            gif_policy.intent_kind or "none",
            " | ".join(gif_policy.reasons[:6]),
        )
        if gif_interpretation is not None:
            logger.info(
                "social_gif_proxy_interpreted room_id=%s message_id=%s reaction=%s confidence=%s ambiguity=%s cue=%s",
                message.room_id,
                message.message_id,
                gif_interpretation.reaction_class,
                gif_interpretation.confidence_level,
                gif_interpretation.ambiguity_level,
                gif_interpretation.cue_disposition,
            )
        await self._publish(
            self.settings.room_turn_policy_channel,
            "social.turn.policy.v1",
            decision,
        )
        if decision.repair_signal is not None:
            logger.info(
                "social_repair_signal_detected room_id=%s message_id=%s type=%s confidence=%.2f rationale=%s",
                message.room_id,
                message.message_id,
                decision.repair_signal.repair_type,
                decision.repair_signal.confidence,
                decision.repair_signal.rationale,
            )
            await self._publish(
                self.settings.room_repair_signal_channel,
                "social.repair.signal.v1",
                decision.repair_signal,
            )
        if decision.repair_decision is not None:
            logger.info(
                "social_repair_decision_chosen room_id=%s message_id=%s decision=%s confidence=%.2f rationale=%s",
                message.room_id,
                message.message_id,
                decision.repair_decision.decision,
                decision.repair_decision.confidence,
                decision.repair_decision.rationale,
            )
            await self._publish(
                self.settings.room_repair_decision_channel,
                "social.repair.decision.v1",
                decision.repair_decision,
            )
        if decision.epistemic_signal is not None:
            logger.info(
                "social_epistemic_signal_detected room_id=%s message_id=%s claim_kind=%s confidence=%s ambiguity=%s rationale=%s",
                message.room_id,
                message.message_id,
                decision.epistemic_signal.claim_kind,
                decision.epistemic_signal.confidence_level,
                decision.epistemic_signal.ambiguity_level,
                decision.epistemic_signal.rationale,
            )
            await self._publish(
                self.settings.room_epistemic_signal_channel,
                "social.epistemic.signal.v1",
                decision.epistemic_signal,
            )
        if decision.epistemic_decision is not None:
            logger.info(
                "social_epistemic_decision_chosen room_id=%s message_id=%s decision=%s claim_kind=%s rationale=%s",
                message.room_id,
                message.message_id,
                decision.epistemic_decision.decision,
                decision.epistemic_decision.claim_kind,
                decision.epistemic_decision.rationale,
            )
            await self._publish(
                self.settings.room_epistemic_decision_channel,
                "social.epistemic.decision.v1",
                decision.epistemic_decision,
            )

        if not decision.should_speak:
            skip_reason = self._policy_skip_reason(decision)
            if skip_reason not in {"duplicate_message", "self_message"}:
                self._room_state.setdefault(self._room_key(message), RoomState()).consecutive_orion_turns = 0
            logger.info(
                "room_turn_skipped platform=%s room_id=%s message_id=%s reason=%s",
                message.platform,
                message.room_id,
                message.message_id,
                skip_reason,
            )
            await self.answers.write_row(self.settings.room_skipped_channel, "external.room.turn.skipped.v1",
                                         self._skip_event(message, skip_reason, decision=decision))
            if self._belongs_in_ledger(message):
                self.ledger.add_inbound(message, now=self.now(), owed=False)
            return {"status": "skipped", "reason": skip_reason, "message_id": message.message_id}

        self.ledger.add_inbound(message, now=self.now(), owed=True, extras={
            "decision": decision, "gif_policy": gif_policy, "gif_observed_signal": gif_observed_signal,
            "gif_interpretation": gif_interpretation})
        return {"status": "accepted", "message_id": message.message_id}

    def _belongs_in_ledger(self, message: CallSyneRoomMessageV1) -> bool:
        """Orion's own echo is in the ledger as the reply already; a room off the allowlist is none of its threads."""
        allowed = self.settings.social_bridge_room_allowlist
        return bool(message.message_id) and not self._is_self_message(message) and (not allowed or message.room_id in allowed)

    def belongs_in_ledger_row(self, row: Mapping[str, Any]) -> bool:
        """The same for a stored row. Rows that say what is done with always count."""
        if row.get("direction") != "inbound":
            return True
        allowed = self.settings.social_bridge_room_allowlist
        name = str(row.get("sender_name") or "").strip().lower()
        own = row.get("sender_id") in self.settings.social_bridge_self_participant_ids or (
            bool(name) and name == self.settings.social_bridge_self_name.strip().lower())
        return not own and (not allowed or row.get("room_id") in allowed)

    async def _poll_callsyne_loop(self) -> None:
        logger.info(
            "callsyne_poll_started room_id=%s interval_sec=%s path=%s",
            self.settings.social_bridge_callsyne_poll_room_id,
            self.settings.social_bridge_callsyne_poll_interval_sec,
            self.settings.social_bridge_callsyne_poll_path,
        )
        interval = max(float(self.settings.social_bridge_callsyne_poll_interval_sec), 0.5)
        while True:
            await self.poll_callsyne_once()
            await asyncio.sleep(interval)

    async def poll_callsyne_once(self) -> None:
        if self._polling_path_is_post_only():
            self._log_polling_path_blocked()
            return
        since_message_id = str(self._poll_last_seen_message_id) if self._poll_last_seen_message_id is not None else (
            self.settings.social_bridge_callsyne_poll_since_message_id.strip() or None
        )
        try:
            raw = await self.callsyne_client.fetch_recent_messages(
                path=self.settings.social_bridge_callsyne_poll_path,
                room_id=self.settings.social_bridge_callsyne_poll_room_id,
                limit=self.settings.social_bridge_callsyne_poll_limit,
                since_message_id=since_message_id,
            )
            messages = self._extract_callsyne_messages(raw)
            logger.info(
                "callsyne_poll_fetch_ok room_id=%s fetched=%s since_message_id=%s",
                self.settings.social_bridge_callsyne_poll_room_id,
                len(messages),
                since_message_id or "",
            )
        except Exception as exc:
            logger.warning(
                "callsyne_poll_fetch_failed room_id=%s error=%s",
                self.settings.social_bridge_callsyne_poll_room_id,
                exc,
            )
            return

        seen_max = self._poll_last_seen_message_id
        for payload in messages:
            payload = dict(payload or {})
            message_id_raw = str(payload.get("message_id") or payload.get("id") or "").strip()
            if not message_id_raw.isdigit():
                logger.info(
                    "callsyne_poll_message_skipped reason=missing_numeric_message_id message_id=%s",
                    message_id_raw,
                )
                continue
            message_id_num = int(message_id_raw)
            if seen_max is not None and message_id_num <= seen_max:
                logger.info(
                    "callsyne_poll_message_skipped reason=already_seen message_id=%s",
                    message_id_raw,
                )
                continue
            if not payload.get("room_id"):
                payload["room_id"] = self.settings.social_bridge_callsyne_poll_room_id
            normalized = self.normalize_callsyne_message(payload)
            logger.info(
                "callsyne_poll_message_seen room_id=%s message_id=%s sender_id=%s",
                normalized.room_id,
                normalized.message_id,
                normalized.sender_id,
            )
            if self.settings.social_bridge_callsyne_poll_skip_self and self._is_self_message(normalized):
                logger.info(
                    "callsyne_poll_message_skipped reason=self_message room_id=%s message_id=%s",
                    normalized.room_id,
                    normalized.message_id,
                )
                seen_max = max(seen_max or message_id_num, message_id_num)
                continue
            result = await self.accept(payload)
            logger.info(
                "callsyne_poll_process_result room_id=%s message_id=%s status=%s reason=%s",
                normalized.room_id,
                normalized.message_id,
                result.get("status"),
                result.get("reason"),
            )
            seen_max = max(seen_max or message_id_num, message_id_num)

        self._poll_last_seen_message_id = seen_max

    def _extract_callsyne_messages(self, raw: Any) -> list[Dict[str, Any]]:
        if isinstance(raw, list):
            return [item for item in raw if isinstance(item, dict)]
        if isinstance(raw, dict):
            for key in ("messages", "items", "data", "results"):
                values = raw.get(key)
                if isinstance(values, list):
                    return [item for item in values if isinstance(item, dict)]
        return []

    def _policy_decision(
        self,
        message: CallSyneRoomMessageV1,
        *,
        social_memory: Dict[str, Any],
    ) -> SocialTurnPolicyDecisionV1:
        mode = self._policy_mode()
        if not self.settings.social_bridge_enabled:
            return self.policy._decision(
                message=message,
                decision="skip",
                should_speak=False,
                reasons=["bridge disabled"],
                mode=mode,
                addressed=False,
                cooldown_active=False,
                consecutive_limit_hit=False,
                quiet_room=True,
                novelty_score=0.0,
                continuity_score=0.0,
                open_thread=None,
            )
        if self.settings.social_bridge_room_allowlist and message.room_id not in self.settings.social_bridge_room_allowlist:
            return self.policy._decision(
                message=message,
                decision="skip",
                should_speak=False,
                reasons=["room not allowlisted"],
                mode=mode,
                addressed=False,
                cooldown_active=False,
                consecutive_limit_hit=False,
                quiet_room=True,
                novelty_score=0.0,
                continuity_score=0.0,
                open_thread=None,
            )
        if not message.message_id:
            return self.policy._decision(
                message=message,
                decision="skip",
                should_speak=False,
                reasons=["missing transport message id"],
                mode=mode,
                addressed=False,
                cooldown_active=False,
                consecutive_limit_hit=False,
                quiet_room=True,
                novelty_score=0.0,
                continuity_score=0.0,
                open_thread=None,
            )

        state = self._room_state.setdefault(self._room_key(message), RoomState())
        addressed = self._is_addressed_to_orion(message)
        now = float(self._clock())
        cooldown_active = False
        if state.last_outbound_at is not None and self.settings.social_bridge_cooldown_sec > 0:
            cooldown_active = (now - state.last_outbound_at) < float(self.settings.social_bridge_cooldown_sec)
        # For two AIs. A person is always heard, also in a thread where an AI used the limit up.
        consecutive_limit_hit = (
            message.sender_kind != "human"
            and self.settings.social_bridge_max_consecutive_orion_turns > 0
            and state.consecutive_orion_turns >= self.settings.social_bridge_max_consecutive_orion_turns
        )
        decision = self.policy.evaluate(
            message=message,
            context=PolicyContext(
                social_memory=social_memory,
                is_duplicate=False,     # ``accept`` stops a second delivery before this
                is_self_message=self._is_self_message(message),
                addressed=addressed,
                cooldown_active=cooldown_active,
                consecutive_limit_hit=consecutive_limit_hit,
            ),
            mode=mode,
        )

        return decision

    def _policy_mode(self) -> str:
        if self.settings.social_bridge_only_when_addressed:
            return "addressed_only"
        return self.settings.social_bridge_autonomy_mode

    def _policy_skip_reason(self, decision: SocialTurnPolicyDecisionV1) -> str:
        if decision.cooldown_active:
            return "cooldown_active"
        if decision.consecutive_limit_hit:
            return "max_consecutive_orion_turns"
        if any("self-loop" in reason for reason in decision.reasons):
            return "self_message"
        if any("duplicate" in reason for reason in decision.reasons):
            return "duplicate_message"
        if any("allowlisted" in reason for reason in decision.reasons):
            return "room_not_allowlisted"
        if any("addressed_only" in reason for reason in decision.reasons):
            return "not_addressed"
        if any("low novelty" in reason for reason in decision.reasons):
            return "low_novelty"
        if any("peer_targeted_elsewhere" in reason for reason in decision.reasons):
            return "peer_targeted_elsewhere"
        if any("aimed at another participant" in reason for reason in decision.reasons):
            return "peer_targeted_elsewhere"
        if any("bridge disabled" in reason for reason in decision.reasons):
            return "bridge_disabled"
        if any("missing transport message id" in reason for reason in decision.reasons):
            return "missing_message_id"
        return "policy_wait"

    def _is_self_message(self, message: CallSyneRoomMessageV1) -> bool:
        if message.sender_id in self.settings.social_bridge_self_participant_ids:
            return True
        if message.metadata.get("sender_is_self") is True:
            return True
        sender_name = str(message.sender_name or "").strip().lower()
        self_name = self.settings.social_bridge_self_name.strip().lower()
        return bool(sender_name and self_name and sender_name == self_name)

    def _is_addressed_to_orion(self, message: CallSyneRoomMessageV1) -> bool:
        if message.mentions_orion:
            return True
        if message.reply_to_sender_id and message.reply_to_sender_id in self.settings.social_bridge_self_participant_ids:
            return True
        text = str(message.text or "").strip().lower()
        if any(alias in text for alias in ("oríon", "orion", "@orion", "orion-sapienform")):
            return True
        return bool(message.metadata.get("reply_target_is_orion"))

    def _room_key(self, message: CallSyneRoomMessageV1) -> str:
        return f"{message.platform}:{message.room_id}:{message.thread_id or 'room'}"

    def _session_id(self, message: CallSyneRoomMessageV1) -> str:
        return f"{self.settings.social_bridge_session_namespace}:{message.platform}:{message.room_id}:{message.thread_id or 'room'}"

    def _participant(self, message: CallSyneRoomMessageV1) -> ExternalRoomParticipantV1:
        return ExternalRoomParticipantV1(
            participant_ref=f"{message.platform}:{message.room_id}:{message.sender_id}",
            platform=message.platform,
            room_id=message.room_id,
            participant_id=message.sender_id,
            participant_name=message.sender_name,
            participant_kind=message.sender_kind,
            last_message_id=message.message_id,
            last_seen_at=message.created_at,
            metadata={
                "thread_id": message.thread_id,
                "source": self.settings.service_name,
            },
        )

    def _intake_event(self, message: CallSyneRoomMessageV1, *, correlation_id: str | None = None) -> ExternalRoomMessageV1:
        return ExternalRoomMessageV1(
            correlation_id=correlation_id,
            platform=message.platform,
            room_id=message.room_id,
            thread_id=message.thread_id,
            transport_message_id=message.message_id,
            reply_to_message_id=message.reply_to_message_id,
            sender_id=message.sender_id,
            sender_name=message.sender_name,
            sender_kind=message.sender_kind,
            text=message.text,
            source=self.settings.service_name,
            observed_at=_utcnow_iso(),
            transport_ts=message.created_at,
            raw_payload=message.raw_payload,
            metadata=message.metadata,
        )

    def _skip_event(
        self,
        message: CallSyneRoomMessageV1,
        reason: str,
        *,
        correlation_id: str | None = None,
        decision: SocialTurnPolicyDecisionV1 | None = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> ExternalRoomTurnSkippedV1:
        base = self._intake_event(message, correlation_id=correlation_id)
        payload = base.model_dump(mode="json")
        for own in ("skip_reason", "direction", "event_type"):     # the skip row's own, not the message's: "inbound" reads as owed
            payload.pop(own, None)
        metadata = {**(payload.get("metadata") or {}), **(extra or {})}
        if decision is not None:
            metadata["policy_decision"] = decision.model_dump(mode="json")
            metadata["policy_reasons"] = list(decision.reasons)
        payload["metadata"] = metadata
        return ExternalRoomTurnSkippedV1(**payload, skip_reason=reason)

    def _delivery_event(
        self,
        message: CallSyneRoomMessageV1,
        *,
        correlation_id: str,
        reply_text: str,
        posted_message_id: str,
        delivery_raw: Dict[str, Any],
        delivery_ok: bool = True,
        delivery_error: str | None = None,
        gif_policy: SocialGifPolicyDecisionV1 | None = None,
        about: Mapping[str, Any] | None = None,     # the ids it answers, the lane, how long the turn took
    ) -> ExternalRoomPostResultV1:
        return ExternalRoomPostResultV1(
            correlation_id=correlation_id,
            platform=message.platform,
            room_id=message.room_id,
            thread_id=message.thread_id,
            transport_message_id=posted_message_id or f"posted-{uuid4()}",
            reply_to_message_id=message.message_id,
            sender_id=self.settings.social_bridge_self_participant_ids[0] if self.settings.social_bridge_self_participant_ids else self.settings.service_name,
            sender_name=self.settings.social_bridge_self_name,
            sender_kind="peer_ai",
            text=reply_text,
            source=self.settings.service_name,
            observed_at=_utcnow_iso(),
            transport_ts=_utcnow_iso(),
            raw_payload=delivery_raw,
            metadata={
                "inbound_message_id": message.message_id,
                "answers": [message.message_id],
                "thread_id": message.thread_id,
                "chat_profile": "social_room",
                "social_gif_policy": gif_policy.model_dump(mode="json") if gif_policy else None,
            } | self._gif_transport_metadata(gif_policy) | dict(about or {}),
            delivery_ok=delivery_ok,
            delivery_error=delivery_error,
        )

    def record_outbound(self, taken: Taken, *, gif_policy: SocialGifPolicyDecisionV1 | None = None) -> None:
        """The turn limit stops two AIs from answering each other for ever. A person in the turn starts the count again."""
        message = taken.owed[-1].message
        from_a_person = any(o.message.sender_kind == "human" for o in taken.owed)
        state = self._room_state.setdefault(self._room_key(message), RoomState())
        state.last_outbound_at = float(self._clock())
        state.consecutive_orion_turns = 0 if from_a_person else state.consecutive_orion_turns + 1
        state.gif_usage_state = update_live_gif_usage_state(
            usage_state=state.gif_usage_state,
            policy=gif_policy,
            platform=message.platform,
            room_id=message.room_id,
            thread_key=gif_policy.thread_key if gif_policy else message.thread_id,
            target_participant_id=gif_policy.target_participant_id if gif_policy else message.target_participant_id,
            target_participant_name=gif_policy.target_participant_name if gif_policy else message.target_participant_name,
        )

    def _effective_gif_usage_state(self, message: CallSyneRoomMessageV1, *, social_memory: Dict[str, Any]) -> SocialGifUsageStateV1 | None:
        state = self._room_state.get(self._room_key(message))
        if state and state.gif_usage_state is not None:
            return state.gif_usage_state
        room = dict(social_memory.get("room") or {})
        raw = room.get("gif_usage_state")
        if isinstance(raw, dict) and raw:
            return SocialGifUsageStateV1.model_validate(raw)
        return None

    def _gif_transport_metadata(self, gif_policy: SocialGifPolicyDecisionV1 | None) -> Dict[str, Any]:
        if gif_policy is None or not gif_policy.gif_allowed or gif_policy.decision_kind != "text_plus_gif":
            return {}
        if str((gif_policy.metadata or {}).get("transport_supports_media_hints") or "").strip().lower() != "true":
            return {}
        intent = gif_policy.selected_intent
        if intent is None:
            return {}
        return {
            "gif_intent": intent.intent_kind,
            "gif_query": intent.gif_query,
            "media_hint": {
                "kind": "gif",
                "provider": intent.provider_hint,
                "intent_kind": intent.intent_kind,
                "query": intent.gif_query,
            },
        }

    async def _publish(self, channel: str, kind: str, payload: Any) -> None:
        if self.bus is not None and getattr(self.bus, "enabled", False):
            await self.bus.publish(channel, self._envelope(kind, payload))

    async def publish_heard(self, channel: str, kind: str, payload: Any) -> None:
        """For a row that must be stored. orion-sql-writer is the one plain subscriber of these channels: with none, the
        message is gone, and Redis says nothing about it."""
        if self.bus is None or not getattr(self.bus, "enabled", False):
            return
        if await self.bus._publish_counting_listeners(channel, self._envelope(kind, payload)) == 0:
            raise RuntimeError("no database writer listens")

    def _envelope(self, kind: str, payload: Any) -> BaseEnvelope:
        envelope = BaseEnvelope(
            kind=kind,
            source=ServiceRef(
                name=self.settings.service_name,
                version=self.settings.service_version,
                node=self.settings.node_name,
            ),
            payload=payload.model_dump(mode="json") if hasattr(payload, "model_dump") else payload,
        )
        # orion-sql-writer takes the row's correlation_id from the envelope, not from the payload.
        try:
            envelope = envelope.model_copy(update={"correlation_id": UUID(str(getattr(payload, "correlation_id", None)))})
        except ValueError:
            pass    # none given, or not an id the envelope can carry: it keeps its own
        return envelope

    async def _load_social_memory(self, message: CallSyneRoomMessageV1) -> Dict[str, Any]:
        try:
            return await self.social_memory_client.get_summary(
                platform=message.platform,
                room_id=message.room_id,
                participant_id=message.sender_id,
            )
        except Exception as exc:
            logger.debug(
                "social_memory_lookup_failed room_id=%s participant_id=%s error=%s",
                message.room_id,
                message.sender_id,
                exc,
            )
            return {}
