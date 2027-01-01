from __future__ import annotations

import asyncio
import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import uuid4

from app.settings import get_settings
from app.town_self_start import TownSelfStart, build_act_gate
from app.town_sessions import TownConfig, TownSessionController

from orion.autonomy.fcc_env import expand_env_path, load_fcc_env
from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.core.bus.codec import OrionCodec
from orion.core.bus.resilience import publish_with_reconnect, run_subscription
from orion.core.bus.rpc_health_publish import RpcHealthPublisher
from orion.embodiment import aitown_client
from orion.rest_mode.state import AITOWN_HOST
from orion.rest_mode.store import RestReader
from orion.embodiment.arbiter import ArbiterState, decide
from orion.embodiment.intents import build_intent
from orion.embodiment.worldmap import walkable_tiles
from orion.embodiment.perception import build_perception
from orion.embodiment.resolver import resolve_destination
from orion.embodiment.salience import SalienceState, evaluate_salience
from orion.embodiment.speech import (
    build_speech_prompt,
    is_injectable,
    is_partner_echo,
    is_self_repeat,
    partner_echo_overlap,
    reply_adds_negation,
    should_speak,
)
from orion.embodiment.dead_chat import should_abandon_dead_chat
from orion.journaler.schemas import JournalTriggerV1
from orion.schemas.chat_history import ChatHistoryTurnEnvelope, ChatHistoryTurnV1
from orion.schemas.said import SPEAKER_UNKNOWN
from orion.schemas.social_chat import SocialRoomTurnV1
from orion.schemas.embodiment import (
    EMBODIMENT_OUTCOME_KIND,
    EMBODIMENT_PERCEPTION_KIND,
    EmbodimentIntentV1,
    EmbodimentOutcomeV1,
    WorldPerceptionV1,
)
from orion.town_cast import ORION_DISPLAY_NAME, slug_for_name, thread_id_for

logger = logging.getLogger("orion.embodiment.worker")

# An unprocessed accept is resent at most this often (the engine's invite times out at 60 s).
ACCEPT_RESEND_SEC = 20.0

# Fixed cross-service contract endpoint (owned by orion-actions). The channel is
# `orion:actions:trigger:journal.v1` and the consumer routes on the dotted kind
# below — this is not operator-tunable, so it lives as a constant, not an env key.
JOURNAL_TRIGGER_CHANNEL = "orion:actions:trigger:journal.v1"
JOURNAL_TRIGGER_KIND = "orion.actions.trigger.journal.v1"

# Existing hub-owned contracts (orion/bus/channels.yaml), reused as-is -- see
# _publish_conversation_memory's docstring for why these are TWO separate
# channels/tables, not one:
# - orion:chat:history:turn (chat.history) -> ChatHistoryLogSQL -> chat_history_log,
#   the table orion-recall actually reads verbatim text from.
# - orion:chat:social:turn (social.turn.v1) -> a *different* table
#   (social_room_turns), whose social.turn.stored.v1 re-emission feeds
#   orion-social-memory's relationship synthesis.
# Embodiment is a new producer on both existing channels, not a new pipeline.
CHAT_HISTORY_TURN_CHANNEL = "orion:chat:history:turn"
SOCIAL_TURN_CHANNEL = "orion:chat:social:turn"
SOCIAL_TURN_KIND = "social.turn.v1"

# orion-social-memory keys relationship continuity on platform:room_id:participant_id
# (services/orion-social-memory/app/models.py). This must be a STABLE venue, not the
# per-exchange conversation_id -- ai-town mints a brand-new conversation_id every time
# two characters start talking, so keying on it fragmented Sofia/Nico/etc.'s
# relationship into a new, disconnected row every single conversation instead of one
# accumulating relationship. Mirrors services/orion-hub/scripts/social_room.py's
# HUB_DIRECT_ROOM_ID = "hub-direct" -- a fixed constant, not world_id, so relationships
# survive a world wipe+reseed (testing:wipeAllTables + init), a real recovery path
# already used in this repo. Only affects the social-memory-facing room_id; chat_history_log's
# session_id stays conversation-scoped (see _publish_conversation_memory).
SOCIAL_MEMORY_ROOM_ID = "aitown-town"

# AI Town canonical conversation inputs. The upstream convex/aiTown/inputs.ts is
# NOT vendored in this checkout, so these follow the AI Town canonical schema.
# TODO(embodiment): confirm names/args against upstream when it is vendored.
START_CONVERSATION_INPUT = "startConversation"
START_TYPING_INPUT = "startTyping"
# NOTE: the `finishSendingMessage` input is NOT sent directly — `messages:writeMessage`
# enqueues it server-side with a numeric timestamp. See `_inject_utterance`.
WRITE_MESSAGE_MUTATION = "messages:writeMessage"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class EmbodimentWorker:
    def __init__(self) -> None:
        self._settings = get_settings()
        self._stop = asyncio.Event()
        self._town_sim_bridge = None
        self._bus = OrionBusAsync(
            self._settings.bus_url, enabled=self._settings.bus_enabled, codec=OrionCodec()
        )
        # RPC-health publish from this same long-lived bus: both town-speech RPCs
        # (_request_utterance_cortex / _request_utterance_quick) run rpc_request on it.
        self._rpc_health_publisher = RpcHealthPublisher(
            enabled=self._settings.rpc_health_publish_enabled and self._settings.bus_enabled,
            bus_getter=lambda: self._bus,
            service=self._settings.service_name,
            node=self._settings.node_name,
            instance="main",
            source=ServiceRef(
                name=self._settings.service_name,
                version=self._settings.service_version,
                node=self._settings.node_name,
            ),
            interval_sec=self._settings.rpc_health_publish_interval_sec,
            include_channel_latency=self._settings.rpc_health_channel_latency_enabled,
        )
        self._arbiter = ArbiterState()
        self._hold_sec = self._settings.deliberate_hold_sec
        self._wander_radius = self._settings.wander_radius
        self._social_cooldown_sec = self._settings.social_cooldown_sec
        self._move_cooldown_sec = self._settings.move_cooldown_sec
        self._last_conversation_start: Optional[datetime] = None
        self._last_move_at: Optional[datetime] = None
        self._last_idle_wander_at: Optional[datetime] = None
        self._last_social_attempt_at: Optional[datetime] = None
        # Throttle for the loop heartbeat log so a healthy (silent) loop is still
        # observable in `docker logs` without spamming on a tight perception interval.
        self._last_heartbeat_log_at: Optional[datetime] = None
        # Serializes the two concurrent process_intent callers (consume loop +
        # idle-wander loop) so the move-cooldown read-then-write cannot double-fire.
        self._actuate_lock = asyncio.Lock()
        self._speaking_conversations: set[str] = set()
        # Conversations Orion has already opened (spoken first in). Guards the
        # "no messages yet -> open" speech path so a persistently failing message
        # fetch (which looks like an empty transcript) can't re-trigger an opener
        # every tick and spam the conversation.
        self._opened_conversations: set[str] = set()
        # Partner-line keys where self-repeat exhaust already fired this turn.
        # Prevents a cortex retry storm every perception tick (live 2026-09-15).
        self._speech_exhausted_partner_lines: set[str] = set()
        # Conversations for which Orion has already issued the one-shot stop that
        # clears its lingering path so the engine (Conversation.tick) orients it
        # toward the partner. Bounded per-convo so we don't fight the engine.
        self._faced_conversations: set[str] = set()
        # Dead-chat abandon clock: when Orion first reached participating, and how
        # many successful injects it has landed in that conversation.
        self._abandon_participating_since_ms: dict[str, float] = {}
        self._abandon_own_utterances: dict[str, int] = {}
        # When a leave was last sent per conversation: one leave, then wait.
        self._abandon_leave_sent_ms: dict[str, float] = {}
        self._accept_sent_ms: dict[str, float] = {}
        # Engine state from the last perception tick; None until first read.
        self._world_running: Optional[bool] = None
        self._rest = RestReader()   # refreshed by the perception tick
        self._salience = SalienceState()
        # Conversation-completion tracking for the journal gate (perception delta).
        self._active_conversation_id: Optional[str] = None
        self._active_conversation_partner: Optional[str] = None
        self._active_conversation_utterances: int = 0
        self._load_fcc_env()
        self._orion_player_id = str(os.environ.get("AITOWN_ORION_PLAYER_ID") or "").strip()
        self._world_id = str(os.environ.get("AITOWN_WORLD_ID") or "").strip()
        try:
            self._locations = json.loads(self._settings.locations_json or "{}")
        except json.JSONDecodeError:
            self._locations = {}
        # Lazily-loaded, cached walkable tile set (static map). None = not-yet-tried
        # or unavailable -> resolver falls back to unconstrained wander.
        self._walkable: Optional[set[tuple[int, int]]] = None
        self._walkable_loaded = False
        # AI Town sessions (2026-10-30): the town runs only in sessions Orion chooses (capped per
        # local day) or that Juniper opens by hand. See app/town_sessions.py.
        self._town = TownSessionController(
            TownConfig.from_settings(self._settings),
            redis_getter=lambda: self._bus.redis,
            world_id_getter=lambda: self._world_id or None,
            bus_getter=lambda: self._bus,
        )
        # Ladder retirement PR 3 (2026-11-05): Orion's sessions start on this service's own timer
        # (app/town_self_start.py), which bids and then asks the controller above. It replaced the
        # dispatch runtime's orion:aitown_session:start:request RPC.
        self._town_self_start = TownSelfStart(
            self._town,
            tick_sec=float(getattr(self._settings, "town_self_start_tick_sec", 300.0)),
            enabled=bool(getattr(self._settings, "town_self_start_enabled", True)),
            gate=build_act_gate(self._settings, self._town),
            shadow_bid_enabled=bool(getattr(self._settings, "physiology_shadow_bid_enabled", True)),
        )

    def _walkable_tiles(self) -> Optional[set[tuple[int, int]]]:
        """Fail-open, cached walkable set from the AI Town map. Fetched once."""
        if self._walkable_loaded:
            return self._walkable
        self._walkable_loaded = True
        try:
            tiles = walkable_tiles(aitown_client.get_world_map(self._world_id or None))
            self._walkable = tiles or None
        except Exception:
            logger.debug("embodiment_worldmap_load_failed", exc_info=True)
            self._walkable = None
        return self._walkable

    def _load_fcc_env(self) -> None:
        for k, v in load_fcc_env(expand_env_path(self._settings.fcc_env_path)).items():
            # AITOWN_* keys must track ~/.fcc/.env updates (world wipe/bootstrap)
            # without requiring a container restart.
            if k.startswith("AITOWN_"):
                os.environ[k] = v
            else:
                os.environ.setdefault(k, v)
        # Explicit override wins over the ~/.fcc/.env value (bridge reachability).
        override = self._settings.aitown_convex_url.strip()
        if override:
            os.environ["AITOWN_CONVEX_URL"] = override

    def _refresh_aitown_runtime(self) -> None:
        """Re-read AI Town ids from the mounted FCC env each perception tick."""
        prev_world = self._world_id
        self._load_fcc_env()
        self._world_id = str(os.environ.get("AITOWN_WORLD_ID") or "").strip()
        self._orion_player_id = str(os.environ.get("AITOWN_ORION_PLAYER_ID") or "").strip()
        if self._world_id != prev_world:
            self._walkable_loaded = False
            self._walkable = None
            logger.info(
                "embodiment_aitown_runtime_refresh world_id=%s player_id=%s",
                self._world_id,
                self._orion_player_id,
            )

    def _service_ref(self) -> ServiceRef:
        return ServiceRef(
            name=self._settings.service_name,
            version=self._settings.service_version,
            node=self._settings.node_name,
        )

    # --- unit-testable core -------------------------------------------------
    def process_intent(self, intent: EmbodimentIntentV1, *, now: datetime) -> EmbodimentOutcomeV1:
        if getattr(self, "_world_running", None) is False:
            # Frozen town: an input now only queues for replay after Unfreeze.
            return EmbodimentOutcomeV1(
                intent_correlation_id=intent.correlation_id, source=intent.source,
                status="denied", reason="town frozen (engine stopped)",
                player_id=self._orion_player_id or None,
            )
        decision = decide(intent, self._arbiter, now=now, hold_sec=self._hold_sec)
        if not decision.accept:
            return EmbodimentOutcomeV1(
                intent_correlation_id=intent.correlation_id, source=intent.source,
                status="preempted", reason=decision.reason, player_id=self._orion_player_id or None,
            )

        player_id = (intent.player_id or self._orion_player_id or "").strip()
        if not player_id:
            return EmbodimentOutcomeV1(
                intent_correlation_id=intent.correlation_id, source=intent.source,
                status="denied", reason="missing AITOWN_ORION_PLAYER_ID (run bootstrap)",
            )

        try:
            players = aitown_client.list_players(world_id=self._world_id or None) or []
        except aitown_client.AitownClientError as exc:
            if AITOWN_HOST in self._rest.resting():   # like a frozen town: shut on purpose, not broken
                return EmbodimentOutcomeV1(
                    intent_correlation_id=intent.correlation_id, source=intent.source,
                    status="denied", reason=f"the town is resting ({AITOWN_HOST} is powered down on purpose)",
                    player_id=player_id,
                )
            return EmbodimentOutcomeV1(
                intent_correlation_id=intent.correlation_id, source=intent.source,
                status="error", reason=f"list_players failed: {exc}", player_id=player_id,
            )

        result = resolve_destination(
            intent, orion_player_id=player_id, players=players,
            locations=self._locations, wander_radius=self._wander_radius,
            walkable=self._walkable_tiles(),
        )
        if result.status == "resolved_noop":
            return EmbodimentOutcomeV1(
                intent_correlation_id=intent.correlation_id, source=intent.source,
                status="resolved_noop", reason=result.reason, player_id=player_id,
            )
        if result.status == "denied" or result.destination is None:
            return EmbodimentOutcomeV1(
                intent_correlation_id=intent.correlation_id, source=intent.source,
                status="denied", reason=result.reason, player_id=player_id,
            )

        if intent.kind == "start_conversation":
            # Enforce social cooldown before any actuation so repeated invites
            # (deliberate or involuntary) cannot spam conversation starts.
            last = self._last_conversation_start
            if last is not None and (now - last) < timedelta(seconds=float(self._social_cooldown_sec)):
                remaining = float(self._social_cooldown_sec) - (now - last).total_seconds()
                return EmbodimentOutcomeV1(
                    intent_correlation_id=intent.correlation_id, source=intent.source,
                    status="denied",
                    reason=f"social cooldown active {remaining:.1f}s remaining",
                    player_id=player_id, resolved_destination=result.destination,
                )
            if not result.ref_player_id:
                return EmbodimentOutcomeV1(
                    intent_correlation_id=intent.correlation_id, source=intent.source,
                    status="denied", reason="start_conversation target has no player id",
                    player_id=player_id, resolved_destination=result.destination,
                )
            try:
                aitown_client.move_to(
                    player_id=player_id, x=result.destination["x"], y=result.destination["y"],
                    world_id=self._world_id or None,
                )
                aitown_client.send_input(
                    name=START_CONVERSATION_INPUT,
                    args={"playerId": player_id, "invitee": result.ref_player_id},
                    world_id=self._world_id or None,
                )
            except aitown_client.AitownClientError as exc:
                return EmbodimentOutcomeV1(
                    intent_correlation_id=intent.correlation_id, source=intent.source,
                    status="error", reason=f"send_input failed: {exc}",
                    player_id=player_id, resolved_destination=result.destination,
                )
            self._last_conversation_start = now
            self._last_move_at = now
            return EmbodimentOutcomeV1(
                intent_correlation_id=intent.correlation_id, source=intent.source,
                status="actuated", reason=f"start_conversation ({result.reason})",
                player_id=player_id, resolved_destination=result.destination, send_input_ok=True,
            )

        # Debounce competing move actuations (multiple deliberate/involuntary
        # producers can each resolve a different destination) to avoid sprite thrash.
        if (
            self._move_cooldown_sec > 0
            and self._last_move_at is not None
            and (now - self._last_move_at) < timedelta(seconds=float(self._move_cooldown_sec))
        ):
            remaining = float(self._move_cooldown_sec) - (now - self._last_move_at).total_seconds()
            return EmbodimentOutcomeV1(
                intent_correlation_id=intent.correlation_id, source=intent.source,
                status="resolved_noop",
                reason=f"move cooldown active {remaining:.1f}s remaining",
                player_id=player_id, resolved_destination=result.destination,
            )

        try:
            aitown_client.move_to(
                player_id=player_id, x=result.destination["x"], y=result.destination["y"],
                world_id=self._world_id or None,
            )
        except aitown_client.AitownClientError as exc:
            return EmbodimentOutcomeV1(
                intent_correlation_id=intent.correlation_id, source=intent.source,
                status="error", reason=f"send_input failed: {exc}",
                player_id=player_id, resolved_destination=result.destination,
            )

        self._last_move_at = now
        return EmbodimentOutcomeV1(
            intent_correlation_id=intent.correlation_id, source=intent.source,
            status="actuated", reason=result.reason, player_id=player_id,
            resolved_destination=result.destination, send_input_ok=True,
        )

    # --- async plumbing -----------------------------------------------------
    async def start(self) -> None:

        if self._settings.town_sim_enabled:
            from orion.embodiment.town_sim_bridge import TownSimBridge
            self._town_sim_bridge = TownSimBridge(self)
            self._town_sim_bridge.start()
        if not self._settings.enabled:
            logger.info("embodiment_worker_disabled ORION_EMBODIMENT_ENABLED=false")
            return
        await self._bus.connect()
        self._rpc_health_publisher.start()
        asyncio.create_task(self._consume_loop(), name="embodiment-consume")
        asyncio.create_task(self._town_loop(), name="embodiment-town-sessions")
        self._town_self_start.begin()
        if self._settings.perception_interval_sec > 0:
            asyncio.create_task(self._perception_loop(), name="embodiment-perception")

    async def stop(self) -> None:

        if self._town_sim_bridge is not None:
            await self._town_sim_bridge.stop()
            self._town_sim_bridge = None
        self._stop.set()
        await self._town_self_start.stop()
        await self._rpc_health_publisher.stop()
        await self._bus.close()

    async def _consume_loop(self) -> None:
        # Resubscribes with backoff after a Redis drop instead of ending the loop.
        await run_subscription(
            self._bus, self._settings.channel_intent, self._handle_logged,
            stop_event=self._stop, name="embodiment-intent",
        )

    async def _town_loop(self) -> None:
        """The session controller's own clock: the cap check must not wait on a slow perception tick."""
        interval = max(1.0, float(getattr(self._settings, "town_tick_sec", 10.0)))
        while not self._stop.is_set():
            self._refresh_aitown_runtime()
            try:
                await self._town.tick()
            except Exception:
                logger.exception("embodiment_town_session_tick_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass

    def town_self_start_snapshot(self) -> dict:
        """GET /health -> ``town_self_start``: each tick's result and the refusal counts."""
        return self._town_self_start.snapshot()

    def town_open_quest_snapshot(self) -> dict:
        """GET /health -> ``town_open_quests``: the EMBODIMENT_TOWN_ORION_OPEN_QUESTS_MAX
        gate -- how many board reads it has paid and how many quests it refused. The
        bridge only exists once town_sim is started, so say so instead of lying with 0s."""
        bridge = self._town_sim_bridge
        if bridge is None:
            return {
                "started": False,
                "max": int(getattr(self._settings, "town_orion_open_quests_max", 2)),
            }
        return {"started": True, **bridge.open_quest_gate_status()}

    async def _handle_logged(self, raw_msg: dict) -> None:
        try:
            await self._handle(raw_msg)
        except Exception:
            logger.exception("embodiment_handle_failed")

    async def _handle(self, raw_msg: dict) -> None:
        decoded = self._bus.codec.decode(raw_msg.get("data"))
        if not decoded.ok:
            logger.warning("embodiment_decode_failed: %s", decoded.error)
            return
        try:
            intent = EmbodimentIntentV1.model_validate(decoded.envelope.payload or {})
        except ValueError as exc:
            logger.error("embodiment_invalid_intent err=%s", exc)
            return
        await self._actuate(intent, now=_utcnow())

    async def _actuate(self, intent: EmbodimentIntentV1, *, now: datetime) -> EmbodimentOutcomeV1:
        """Serialized actuate+publish. The lock keeps the cooldown check and the
        ``_last_move_at`` write atomic across the consume and idle-wander loops."""
        async with self._actuate_lock:
            outcome = await asyncio.to_thread(self.process_intent, intent, now=now)
        await self._publish_outcome(outcome)
        return outcome

    async def _publish_outcome(self, outcome: EmbodimentOutcomeV1) -> None:
        env = BaseEnvelope(
            kind=EMBODIMENT_OUTCOME_KIND, source=self._service_ref(),
            correlation_id=uuid4(), payload=outcome.model_dump(mode="json"),
        )
        try:
            await publish_with_reconnect(
                self._bus, self._settings.channel_outcome, env, log_label="embodiment_outcome"
            )
        except Exception:
            logger.exception("embodiment_outcome_publish_failed")

    # --- memory / journal ---------------------------------------------------
    async def _maybe_journal_episode(self, event: dict) -> Optional[str]:
        """Gated, deduped, fail-open journal emit for salient town episodes.

        Off unless ``memory_enabled``. The pure salience gate (bounded/deduped by
        ``self._salience``) decides whether the event is an episode and produces
        the who/what summary. A salient event publishes exactly one
        ``JournalTriggerV1`` (trigger_kind ``town_episode`` / source_kind
        ``embodiment``) to the actions journal channel. Never crashes the worker.
        """
        if not getattr(self._settings, "memory_enabled", False):
            return None
        try:
            evaluation = evaluate_salience(event, self._salience)
        except Exception:
            logger.exception("embodiment_salience_eval_failed")
            return None
        if not evaluation.salient:
            return None
        summary = (evaluation.summary or "").strip()
        if not summary:
            # No real who/what content -> refuse to emit an empty-shell episode.
            logger.warning("embodiment_journal_skipped_empty_summary event_type=%s", event.get("type"))
            return None
        prompt_seed = None
        spawned_correlation_id = None
        if getattr(self._settings, "conversation_memory_enabled", False):
            transcript = event.get("transcript") or []
            lines = [
                f"{m.get('author') or 'unknown'}: {m.get('text')}"
                for m in transcript if str(m.get("text") or "").strip()
            ]
            # ai-town caps a conversation at MAX_CONVERSATION_MESSAGES (8 upstream),
            # so this is naturally bounded -- no extra truncation needed here.
            if lines:
                prompt_seed = "\n".join(lines)
            spawned_correlation_id = event.get("spawned_correlation_id")
        try:
            trigger = JournalTriggerV1(
                trigger_kind="town_episode",
                source_kind="embodiment",
                summary=summary,
                source_ref=evaluation.source_ref,
                prompt_seed=prompt_seed,
                spawned_correlation_id=spawned_correlation_id,
            )
            env = BaseEnvelope(
                kind=JOURNAL_TRIGGER_KIND, source=self._service_ref(),
                correlation_id=uuid4(), payload=trigger.model_dump(mode="json"),
            )
            await publish_with_reconnect(
                self._bus, JOURNAL_TRIGGER_CHANNEL, env, log_label="embodiment_journal"
            )
        except Exception:
            logger.exception("embodiment_journal_publish_failed")
            return None
        return evaluation.source_ref or summary

    async def _publish_conversation_memory(
        self, *, convo_id: str, other: Optional[dict], prompt_text: str, response_text: str,
    ) -> Optional[str]:
        """Feed one Orion<->partner exchange into two EXISTING hub-owned rails.

        Off unless ``conversation_memory_enabled``. Tags ``platform="aitown"`` and
        ``participant_kind`` "human"/"npc" (from ``perception.py``'s forwarded
        ``is_human``), using the same ``external_room``/``external_participant``
        client_meta convention hub's own social_room already uses, so a human
        participant here gets exactly the same (lack of dedicated) privacy
        handling as any other Orion-Juniper conversation -- not more, not less.

        Two separate, non-overlapping targets (confirmed via orion-sql-writer's
        own kind->model routing, `app/settings.py`'s SQL_MODEL_KIND_MAP):
          - ``orion:chat:history:turn`` (``chat.history``) -> ``ChatHistoryLogSQL``
            -> ``chat_history_log``, the table orion-recall actually reads
            verbatim text from. This is the genuine verbatim-recall half.
          - ``orion:chat:social:turn`` (``social.turn.v1``) -> a *different*
            table (``social_room_turns``, via ``SocialRoomTurnSQL``) -- NOT
            chat_history_log -- whose re-emitted ``social.turn.stored.v1`` feeds
            orion-social-memory's relationship synthesis. This is the synthesis
            half, not a second verbatim copy.
        Both publishes share one correlation_id so a later journal entry for
        this conversation can cross-reference the exact exchange(s) via
        ``JournalTriggerV1.spawned_correlation_id``.

        Fail-open: never raises into the speech loop. Returns the shared
        correlation_id (for that cross-reference) or None if skipped/failed.
        """
        if not getattr(self._settings, "conversation_memory_enabled", False):
            return None
        other = other or {}
        participant_id = str(other.get("player_id") or "").strip()
        if not participant_id:
            return None
        participant_kind = "human" if other.get("is_human") else "npc"
        participant_name = str(other.get("name") or participant_id)
        correlation_id = str(uuid4())
        # chat_history may keep the Convex player_id; social-memory-facing
        # participant_id is the town_cast slug when known.
        chat_external_participant = {
            "participant_id": participant_id,
            "participant_name": participant_name,
            "participant_kind": participant_kind,
        }
        # chat_history_log's room_id stays conversation-scoped -- verbatim log
        # grouping genuinely should distinguish separate conversation instances.
        chat_client_meta = {
            "external_room": {"platform": "aitown", "room_id": convo_id},
            "external_participant": chat_external_participant,
        }
        slug = slug_for_name(participant_name)
        social_client_meta = None
        if slug is not None:
            social_room = {"platform": "aitown", "room_id": SOCIAL_MEMORY_ROOM_ID}
            thread_id = thread_id_for(ORION_DISPLAY_NAME, participant_name)
            if thread_id:
                social_room["thread_id"] = thread_id
            social_client_meta = {
                "external_room": social_room,
                "external_participant": {
                    "participant_id": slug,
                    "participant_name": participant_name,
                    "participant_kind": participant_kind,
                },
            }
        try:
            chat_turn = ChatHistoryTurnV1(
                correlation_id=correlation_id,
                source=self._settings.service_name,
                prompt=prompt_text,
                response=response_text,
                session_id=f"aitown:{convo_id}",
                client_meta=chat_client_meta,
                # A townsperson's words, never Juniper's. The town table stores no speaker; the event's readers do read it.
                speaker=SPEAKER_UNKNOWN,
                speaker_basis="none",
                door="town",
            )
            chat_env = ChatHistoryTurnEnvelope(
                source=self._service_ref(),
                correlation_id=correlation_id,
                payload=chat_turn,
            )
            await publish_with_reconnect(
                self._bus, CHAT_HISTORY_TURN_CHANNEL, chat_env, log_label="embodiment_chat_history_turn"
            )
        except Exception:
            logger.exception("embodiment_chat_history_turn_publish_failed convo=%s", convo_id)
        if social_client_meta is not None:
            try:
                social_turn = SocialRoomTurnV1(
                    correlation_id=correlation_id,
                    session_id=f"aitown:{convo_id}",
                    source=self._settings.service_name,
                    prompt=prompt_text,
                    response=response_text,
                    text=f"{participant_name}: {prompt_text}\nOrion: {response_text}".strip(),
                    tags=["aitown"],
                    client_meta=social_client_meta,
                )
                social_env = BaseEnvelope(
                    kind=SOCIAL_TURN_KIND, source=self._service_ref(),
                    correlation_id=correlation_id, payload=social_turn.model_dump(mode="json"),
                )
                await publish_with_reconnect(
                    self._bus, SOCIAL_TURN_CHANNEL, social_env, log_label="embodiment_social_turn"
                )
            except Exception:
                logger.exception("embodiment_social_turn_publish_failed convo=%s", convo_id)
        return correlation_id

    def _fetch_participant_continuity(self, participant_name: str, convo_id: str) -> Optional[str]:
        """Read-back half of conversation memory: the partner's already-synthesized
        orion-social-memory relationship summary, as a short natural-language string
        for the speech prompt's metadata (not the user_message itself -- see
        chat_quick.j2's aitown_participant_continuity block).

        Off unless conversation_memory_enabled (same flag that gates writing this
        data in the first place). Fail-open: any error/timeout/missing-row returns
        None, and the caller degrades to no continuity rather than blocking speech.

        Queries the fixed SOCIAL_MEMORY_ROOM_ID, not convo_id (only used here for
        logging context) -- must match whatever room_id _publish_conversation_memory
        writes under, or this would always find nothing. ``participant_id`` in the
        query is the town_cast slug for ``participant_name``; unknown names skip
        HTTP (fail-open).
        """
        def _absent(reason: str) -> None:
            # Reason and length only. The summary text is partner continuity, not a log line.
            logger.info(
                "embodiment_participant_continuity_absent convo=%s reason=%s",
                convo_id, reason,
            )

        if not getattr(self._settings, "conversation_memory_enabled", False):
            _absent("disabled")
            return None
        base = str(getattr(self._settings, "social_memory_url", "") or "").rstrip("/")
        slug = slug_for_name(participant_name)
        if not base:
            _absent("no_base")
            return None
        if slug is None:
            _absent("no_slug")
            return None
        timeout = float(getattr(self._settings, "social_memory_timeout_sec", 3.0))
        params = urllib.parse.urlencode({
            "platform": "aitown", "room_id": SOCIAL_MEMORY_ROOM_ID, "participant_id": slug,
        })
        try:
            req = urllib.request.Request(f"{base}/summary?{params}", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError):
            _absent("fetch_failed")
            logger.debug("embodiment_social_memory_fetch_failed convo=%s", convo_id, exc_info=True)
            return None
        except Exception:
            _absent("fetch_failed")
            logger.exception("embodiment_social_memory_fetch_failed convo=%s", convo_id)
            return None
        participant = data.get("participant") if isinstance(data, dict) else None
        if not isinstance(participant, dict):
            _absent("no_participant")
            return None
        summary = str(participant.get("safe_continuity_summary") or "").strip()
        if not summary:
            _absent("empty_summary")
            return None
        logger.info(
            "embodiment_participant_continuity_present convo=%s chars=%d",
            convo_id, len(summary),
        )
        return summary

    @staticmethod
    def _conversation_partner_name(perception: WorldPerceptionV1, convo: dict) -> Optional[str]:
        """Best-effort human name of Orion's conversation partner.

        Prefers an explicit partner name/id on the conversation frame; falls back
        to the nearest perceived player. Returns ``None`` if nothing is known so
        the summary carries "someone" rather than a fabricated name.
        """
        for key in ("with", "partner", "partner_name", "invitee", "other_player_name"):
            val = convo.get(key)
            if val:
                return str(val)
        nearby = perception.nearby_players or []
        if nearby:
            first = nearby[0]
            return str(first.get("name") or first.get("player_id") or "") or None
        return None

    async def _journal_from_perception(self, perception: WorldPerceptionV1) -> None:
        """Derive salient episodes from a perception tick and journal them.

        Two signals, both bounded/deduped downstream by the pure salience gate:
          - conversation completion: the conversation Orion was in is no longer
            active -> emit a ``conversation_completed`` event carrying the partner
            and the count of utterances Orion contributed (0 utterances is not
            salient, so silent fly-bys are dropped by the gate).
          - encounters: each perceived player is offered as an ``encounter``; the
            gate journals only the first sighting of each player and dedupes the
            rest via ``SalienceState.seen_players``.

        Fail-open: never raises into the perception loop.
        """
        if not getattr(self._settings, "memory_enabled", False):
            return
        try:
            convo = perception.active_conversation or {}
            convo_id = str(convo.get("conversation_id") or convo.get("id") or "").strip() or None
            prev_id = self._active_conversation_id
            if prev_id and prev_id != convo_id:
                # Only journal if we know who Orion talked to — a who-less episode
                # would be empty-shell content, so drop it rather than emit "someone".
                if self._active_conversation_partner:
                    await self._maybe_journal_episode({
                        "type": "conversation_completed",
                        "with": self._active_conversation_partner,
                        "utterances": self._active_conversation_utterances,
                        "conversation_id": prev_id,
                        # Last-seen transcript for the conversation that just ended
                        # (see below) -- lets the journal draft from real content
                        # instead of only this templated event dict.
                        "transcript": getattr(self, "_active_conversation_transcript", []),
                        # Cross-references the journal entry to the exact
                        # chat_history_log/social-turn row(s) for this
                        # conversation's last exchange -- see _speak_once.
                        "spawned_correlation_id": getattr(
                            self, "_active_conversation_last_correlation_id", None
                        ),
                    })
                self._active_conversation_partner = None
                self._active_conversation_utterances = 0
                self._active_conversation_transcript = []
                self._active_conversation_last_correlation_id = None
            if convo_id and convo_id != prev_id:
                self._active_conversation_partner = self._conversation_partner_name(perception, convo)
                self._active_conversation_utterances = 0
                self._active_conversation_transcript = []
                self._active_conversation_last_correlation_id = None
            self._active_conversation_id = convo_id
            if convo_id:
                # ai-town's `messages` list is the full running transcript for the
                # conversation each tick, not a delta -- so overwriting here always
                # leaves the most complete snapshot in place by the time the
                # conversation ends and the block above reads it.
                self._active_conversation_transcript = list(convo.get("messages") or [])

            for np_ in perception.nearby_players or []:
                player_id = str(np_.get("player_id") or "").strip()
                if not player_id:
                    continue
                await self._maybe_journal_episode({
                    "type": "encounter",
                    "player_id": player_id,
                    "name": np_.get("name"),
                })
        except Exception:
            logger.exception("embodiment_journal_from_perception_failed")

    # --- perception ---------------------------------------------------------
    async def _emit_perception_once(self) -> Optional[WorldPerceptionV1]:
        player_id = (self._orion_player_id or "").strip()
        if not player_id:
            return None
        town = getattr(self, "_town", None)
        if getattr(self._settings, "world_heartbeat_enabled", False) and not (town is not None and town.cfg.enabled):
            # Legacy always-on heartbeat, read only while town sessions are OFF (the rollback path).
            # With sessions on, the session controller heartbeats during Orion's own sessions only.
            # Wake/keep the engine running so actuation lands (inactive worlds drop inputs).
            try:
                await asyncio.to_thread(aitown_client.heartbeat_world, self._world_id or None)
            except Exception:
                logger.debug("embodiment_world_heartbeat_failed", exc_info=True)
        try:
            players = await asyncio.to_thread(
                aitown_client.list_players, world_id=self._world_id or None
            )
        except Exception:
            if AITOWN_HOST in await self._rest.refresh(lambda: self._bus.redis):
                return None
            logger.exception("embodiment_perception_list_players_failed")
            return None
        # Hub's Freeze button stops the engine. Anything sent while it is stopped
        # queues for replay, and every NPC action waits behind the replay after
        # Unfreeze, so a frozen town gets no perception-driven inputs at all.
        try:
            running = await asyncio.to_thread(aitown_client.engine_running, self._world_id or None)
        except Exception:
            logger.debug("embodiment_engine_state_failed", exc_info=True)
            return None
        if running != getattr(self, "_world_running", None):
            logger.info("embodiment_town_engine running=%s", running)
        self._world_running = running
        if not running:
            return None
        conversations: list = []
        try:
            conversations = await asyncio.to_thread(
                aitown_client.list_conversations, world_id=self._world_id or None
            ) or []
        except Exception:
            # Skip the tick, like a list_players failure: an empty list would read as
            # "no conversation" and reset the per-conversation resend guards.
            logger.debug("embodiment_perception_list_conversations_failed", exc_info=True)
            return None
        # Only fetch the transcript for the conversation Orion is actually
        # participating in (avoids a query per unrelated town conversation).
        messages: list = []
        cid = self._orion_conversation_id(conversations, player_id, want_status="participating")
        if cid:
            try:
                messages = await asyncio.to_thread(
                    aitown_client.list_messages, cid, world_id=self._world_id or None
                ) or []
            except Exception:
                logger.debug("embodiment_perception_list_messages_failed", exc_info=True)
        try:
            perception = build_perception(
                players=players or [], orion_player_id=player_id,
                conversations=conversations, messages=messages,
                locations=getattr(self, "_locations", {}),
                walkable=self._walkable_tiles(),
            )
        except Exception:
            logger.exception("embodiment_perception_build_failed")
            return None
        if perception is None:
            return None
        env = BaseEnvelope(
            kind=EMBODIMENT_PERCEPTION_KIND, source=self._service_ref(),
            correlation_id=uuid4(), payload=perception.model_dump(mode="json"),
        )
        try:
            await publish_with_reconnect(
                self._bus, self._settings.channel_perception, env,
                log_label="embodiment_perception",
            )
        except Exception:
            logger.exception("embodiment_perception_publish_failed")
            return None
        return perception

    @staticmethod
    def _orion_conversation_id(
        conversations: list, player_id: str, *, want_status: Optional[str] = None
    ) -> Optional[str]:
        for cv in conversations or []:
            for p in cv.get("participants") or []:
                if str(p.get("playerId")) == player_id:
                    status = (p.get("status") or {}).get("kind")
                    if want_status is None or status == want_status:
                        return str(cv.get("id"))
        return None

    # --- conversation engagement --------------------------------------------
    async def _engage_conversation(self, perception: WorldPerceptionV1) -> None:
        """Drive Orion into conversations (Orion has no town-AI to do it):
        accept invites, physically walk to the partner to reach `participating`,
        and opportunistically initiate with a nearby player when idle. Fail-open."""
        own = (self._orion_player_id or "").strip()
        if not own:
            return
        convo = perception.active_conversation
        if convo:
            status = convo.get("status")
            cid = str(convo.get("conversation_id") or "")
            other = convo.get("other") or {}
            if status == "invited" and cid:
                # Same class as the leave flood: the invite stays visible until the engine
                # processes the accept, so one accept per conversation per window.
                now_ms = _utcnow().timestamp() * 1000.0
                sent_ms = self._accept_sent_ms.get(cid)
                if sent_ms is not None and now_ms - sent_ms < ACCEPT_RESEND_SEC * 1000.0:
                    return
                self._accept_sent_ms[cid] = now_ms
                try:
                    await asyncio.to_thread(
                        aitown_client.accept_invite,
                        player_id=own, conversation_id=cid, world_id=self._world_id or None,
                    )
                except Exception:
                    logger.debug("embodiment_accept_invite_failed", exc_info=True)
                return
            if status == "walkingOver" and other.get("player_id"):
                # Move onto the partner; AI Town paths us adjacent, which trips the
                # walkingOver -> participating transition once we're within range.
                intent = build_intent(
                    kind="approach_player", source="involuntary",
                    reason="walk to conversation partner", correlation_id=str(uuid4()),
                    player_id=own, ref=str(other.get("player_id")),
                )
                await self._actuate(intent, now=_utcnow())
            elif status == "participating":
                # The engine's Conversation.tick only orients participants who are
                # NOT pathfinding. If Orion reached `participating` still carrying a
                # lingering path, it never faces the partner. Issue one stop (moveTo
                # own current tile) per conversation so the next tick orients Orion.
                # Speech itself is driven by the turn-taking gate in `_speak_once`.
                await self._face_partner_if_pathfinding(perception, own, cid)
                await self._maybe_abandon_dead_chat(perception, own, cid)
            return
        # No active conversation — drop abandon clocks so a later rejoin starts fresh.
        self._abandon_participating_since_ms.clear()
        self._abandon_own_utterances.clear()
        self._abandon_leave_sent_ms.clear()
        self._accept_sent_ms.clear()
        await self._maybe_initiate_conversation(perception)

    async def _maybe_abandon_dead_chat(
        self, perception: WorldPerceptionV1, own: str, cid: str
    ) -> None:
        """Leave a participating conversation that has gone dead. Fail-open."""
        if not cid:
            return
        abandon_sec = float(getattr(self._settings, "conversation_abandon_sec", 0.0) or 0.0)
        if abandon_sec <= 0:
            return
        if cid in self._speaking_conversations:
            # Do not yank the rug while a speech inject is in flight.
            return
        now = _utcnow()
        now_ms = now.timestamp() * 1000.0
        if cid not in self._abandon_participating_since_ms:
            self._abandon_participating_since_ms[cid] = now_ms
        convo = perception.active_conversation or {}
        if not should_abandon_dead_chat(
            status=str(convo.get("status") or ""),
            messages=list(convo.get("messages") or []),
            own_player_id=own,
            now_ms=now_ms,
            abandon_after_ms=abandon_sec * 1000.0,
            own_utterances_this_convo=int(self._abandon_own_utterances.get(cid, 0)),
            participating_since_ms=self._abandon_participating_since_ms.get(cid),
        ):
            return
        # The chat stays visible until the engine processes the leave. Resending every
        # tick queued ~84k leaveConversation inputs on 2026-10-28; every NPC action then
        # timed out behind them and the town froze. One leave per abandon window.
        sent_ms = self._abandon_leave_sent_ms.get(cid)
        if sent_ms is not None and now_ms - sent_ms < abandon_sec * 1000.0:
            return
        # Marked before sending: under a backlog the client times out (30 s) while the
        # input still lands, and an unmarked failure would be resent every tick.
        self._abandon_leave_sent_ms[cid] = now_ms
        try:
            await asyncio.to_thread(
                aitown_client.leave_conversation,
                player_id=own,
                conversation_id=cid,
                world_id=self._world_id or None,
            )
            logger.info("embodiment_dead_chat_abandoned convo=%s", cid)
        except Exception:
            logger.exception("embodiment_dead_chat_abandon_failed convo=%s", cid)
            return
        self._abandon_participating_since_ms.pop(cid, None)
        self._abandon_own_utterances.pop(cid, None)
        self._faced_conversations.discard(cid)
        self._opened_conversations.discard(cid)
        # Drop exhausted partner-line keys for this conversation.
        prefix = f"{cid}:"
        self._speech_exhausted_partner_lines = {
            k for k in self._speech_exhausted_partner_lines if not k.startswith(prefix)
        }
        # Keep cid in _speaking_conversations if a race started speaking; that
        # task's finally will discard. Do not discard here.

    async def _face_partner_if_pathfinding(
        self, perception: WorldPerceptionV1, own: str, cid: str
    ) -> None:
        """Clear Orion's lingering path exactly once per conversation so the engine
        orients it toward the partner.

        Fires only when ``perception.pathfinding`` is truthy — issuing a stop when
        Orion is already stopped would fight the engine's own post-transition move
        and spam inputs.         Guarded per-conversation via ``_faced_conversations``. The
        stop is a ``moveTo`` to Orion's own *current* position — a zero-length path
        the engine resolves to an immediate stop (no micro-move that would keep
        ``pathfinding`` truthy), after which the next ``Conversation.tick`` sets
        ``facing``. Fail-open: never raises into the perception loop.
        """
        if not cid or cid in self._faced_conversations:
            return
        if not getattr(perception, "pathfinding", False):
            return
        pos = perception.position or {}
        try:
            tx = float(pos["x"])
            ty = float(pos["y"])
        except (KeyError, TypeError, ValueError):
            return
        # Mark before actuating so a transient failure still can't re-fire every tick
        # (we prefer under-facing once over spamming stops at the shared engine).
        self._faced_conversations.add(cid)
        try:
            await asyncio.to_thread(
                aitown_client.move_to,
                player_id=own, x=tx, y=ty, world_id=self._world_id or None,
            )
            logger.info(
                "embodiment_face_partner_stop convo=%s pos=(%.2f,%.2f)", cid, tx, ty
            )
        except Exception:
            logger.exception("embodiment_face_partner_stop_failed convo=%s", cid)

    async def _maybe_initiate_conversation(self, perception: WorldPerceptionV1) -> None:
        dist = float(getattr(self._settings, "social_initiate_distance", 0.0) or 0.0)
        if dist <= 0:
            return
        now = _utcnow()
        last = self._last_social_attempt_at
        if last is not None and (now - last).total_seconds() < float(self._social_cooldown_sec):
            return
        candidates = [
            n for n in (perception.nearby_players or [])
            if n.get("player_id") and float(n.get("distance", 1e9)) <= dist
        ]
        if not candidates:
            return
        self._last_social_attempt_at = now
        target = candidates[0]
        intent = build_intent(
            kind="start_conversation", source="involuntary",
            reason="approach nearby player", correlation_id=str(uuid4()),
            player_id=self._orion_player_id or None, ref=str(target.get("player_id")),
        )
        await self._actuate(intent, now=now)

    async def _perception_loop(self) -> None:
        interval = self._settings.perception_interval_sec
        while not self._stop.is_set():
            self._refresh_aitown_runtime()
            try:
                perception = await self._emit_perception_once()
            except Exception:
                logger.exception("embodiment_perception_loop_failed")
                perception = None
            self._maybe_log_heartbeat(perception)
            if perception is not None and getattr(self._settings, "memory_enabled", False):
                try:
                    await self._journal_from_perception(perception)
                except Exception:
                    logger.exception("embodiment_memory_loop_failed")
            if perception is not None and getattr(self._settings, "social_enabled", False):
                try:
                    await self._engage_conversation(perception)
                except Exception:
                    logger.exception("embodiment_social_loop_failed")
            if perception is not None and getattr(self._settings, "speech_enabled", False):
                asyncio.create_task(
                    self._speak_once_safe(perception),
                    name=f"embodiment-speech-{uuid4()}",
                )
            # Don't wander off while engaging a conversation — but only when social
            # engagement is enabled. With it off, a town-initiated invite would
            # otherwise freeze Orion (suppressed wander + no engagement).
            in_conversation = (
                getattr(self._settings, "social_enabled", False)
                and perception is not None
                and perception.active_conversation is not None
            )
            if not in_conversation:
                try:
                    await self._maybe_idle_wander(now=_utcnow())
                except Exception:
                    logger.exception("embodiment_idle_wander_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue

    def _maybe_log_heartbeat(self, perception: Optional[WorldPerceptionV1]) -> None:
        """Emit a throttled INFO heartbeat summarizing the loop's current perception.

        A healthy loop otherwise logs nothing (all loop logs are exception-only), so
        `docker logs` looked dead even while working — which forced live DB probing to
        diagnose the void bug. This is the smallest observability seam: one line every
        ~30s with real perceived state, not fabricated cognition.
        """
        now = _utcnow()
        last = self._last_heartbeat_log_at
        if last is not None and (now - last).total_seconds() < 30.0:
            return
        self._last_heartbeat_log_at = now
        if perception is None:
            logger.info("embodiment_heartbeat perception=none")
            return
        convo = perception.active_conversation or {}
        other = convo.get("other") or {}
        logger.info(
            "embodiment_heartbeat player=%s nearby=%d active_convo=%s status=%s partner=%s facing_partner=%s",
            self._orion_player_id or "?",
            len(perception.nearby_players or []),
            convo.get("conversation_id") or "-",
            convo.get("status") or "-",
            other.get("player_id") or "-",
            convo.get("facing_partner"),
        )

    async def _maybe_idle_wander(self, *, now: datetime) -> None:
        """Self-driven involuntary wander when no move has actuated within
        ``idle_heartbeat_sec``. Off when the setting is 0. Keeps Orion alive when
        no external producer (C/D) is emitting, without fabricating cognition."""
        hb = float(getattr(self._settings, "idle_heartbeat_sec", 0.0) or 0.0)
        if hb <= 0 or not (self._orion_player_id or "").strip():
            return
        # Idle = no actuated move AND no wander attempt within the window. Gating on
        # the attempt (not just actuation) stops a non-actuated wander (noop/preempted)
        # from re-firing every perception tick and spamming the outcome channel.
        recent = max([t for t in (self._last_move_at, self._last_idle_wander_at) if t], default=None)
        if recent is not None and (now - recent).total_seconds() < hb:
            return
        self._last_idle_wander_at = now
        intent = build_intent(
            kind="wander", source="involuntary", reason="idle heartbeat wander",
            correlation_id=str(uuid4()), player_id=self._orion_player_id or None,
        )
        await self._actuate(intent, now=now)

    async def _speak_once_safe(self, perception: WorldPerceptionV1) -> None:
        """Fire-and-forget wrapper so a slow utterance RPC cannot stall perception."""
        try:
            await self._speak_once(perception)
        except Exception:
            logger.exception("embodiment_speech_loop_failed")

    # --- speech (cortex-generated town utterances) --------------------------
    async def _speak_once(self, perception: WorldPerceptionV1) -> Optional[str]:
        """Gated, fail-open speech pass. Own-agent only; one utterance per convo."""
        if not getattr(self._settings, "speech_enabled", False):
            return None
        own = (self._orion_player_id or "").strip()
        if not should_speak(perception, own):
            return None
        convo = perception.active_conversation or {}
        # Only speak once actually participating (not while invited/walkingOver).
        if (convo.get("status") or "") != "participating":
            return None
        convo_id = str(convo.get("conversation_id") or convo.get("id") or "")
        if not convo_id or convo_id in self._speaking_conversations:
            return None
        # Turn-taking: speak only when it's Orion's turn — the last message is from
        # someone else, or the conversation is empty and Orion hasn't opened it yet.
        # Speaking when Orion already spoke last (or re-opening an already-opened
        # convo whose transcript we failed to read) causes self-echo flood loops.
        messages = convo.get("messages") or []
        if messages:
            if str(messages[-1].get("author_id") or "") == own:
                return None
        elif convo_id in self._opened_conversations:
            return None

        partner_prompt_text = ""
        if messages and str(messages[-1].get("author_id") or "") != own:
            partner_prompt_text = str(messages[-1].get("text") or "")
        exhausted_key = f"{convo_id}:{partner_prompt_text.strip().lower()}"
        if exhausted_key in self._speech_exhausted_partner_lines:
            return None

        prompt = build_speech_prompt(perception, own)
        other = convo.get("other") or {}
        partner_name = str(other.get("name") or "").strip()
        participant_continuity = None
        if partner_name:
            try:
                participant_continuity = await asyncio.to_thread(
                    self._fetch_participant_continuity, partner_name, convo_id
                )
            except Exception:
                logger.info(
                    "embodiment_participant_continuity_absent convo=%s reason=%s",
                    convo_id, "fetch_failed",
                )
                logger.debug("embodiment_participant_continuity_fetch_failed convo=%s", convo_id, exc_info=True)
        # Hold the conversation as in-flight through both the utterance request AND
        # the injection so a later perception tick cannot double-inject.
        self._speaking_conversations.add(convo_id)
        try:
            try:
                reply = await self._request_utterance(
                    prompt, correlation_id=str(uuid4()), convo_id=convo_id,
                    participant_continuity=participant_continuity,
                )
            except Exception:
                logger.exception("embodiment_speech_request_failed convo=%s", convo_id)
                reply = ""

            if not is_injectable(reply):
                logger.info("embodiment_speech_empty_reply_skipped convo=%s", convo_id)
                return None

            if is_self_repeat(reply, perception, own) or is_partner_echo(reply, perception, own):
                # Live 2026-09-15: Orion reposted the same line three times with Juniper.
                # Live 2026-12-10: Orion posted Sofia's line back to her word for word.
                # One retry with an explicit no-repeat nudge; then skip inject.
                retry_prompt = (
                    prompt
                    + "\n\nThat repeats a line already in this chat, or it copies their latest line. "
                    "Do not repeat it and do not copy them. Answer their latest line with something new, "
                    "or acknowledge and close if they are leaving."
                )
                try:
                    reply = await self._request_utterance(
                        retry_prompt,
                        correlation_id=str(uuid4()),
                        convo_id=convo_id,
                        participant_continuity=participant_continuity,
                    )
                except Exception:
                    logger.exception("embodiment_speech_self_repeat_retry_failed convo=%s", convo_id)
                    reply = ""
                repeated = is_self_repeat(reply, perception, own)
                echoed = is_partner_echo(reply, perception, own)
                if not is_injectable(reply) or repeated or echoed:
                    # A line can be both. Each token is one failure, so a count of
                    # one is not a count of the other.
                    if repeated:
                        logger.info("embodiment_speech_self_repeat_skipped convo=%s", convo_id)
                    if echoed:
                        score = partner_echo_overlap(reply, perception, own)
                        logger.info(
                            "embodiment_speech_partner_echo_skipped convo=%s overlap=%.2f",
                            convo_id,
                            -1.0 if score is None else score,
                        )
                    if not repeated and not echoed:
                        logger.info("embodiment_speech_empty_reply_skipped convo=%s", convo_id)
                    self._speech_exhausted_partner_lines.add(exhausted_key)
                    return None

            try:
                await asyncio.to_thread(self._inject_utterance, own, convo_id, reply)
            except Exception:
                logger.exception("embodiment_speech_inject_failed convo=%s", convo_id)
                return None
            score = partner_echo_overlap(reply, perception, own)
            if (
                score is not None
                and score >= 0.7
                and not is_partner_echo(reply, perception, own)
                and reply_adds_negation(reply, perception, own)
            ):
                # Only after the line is in. A failed inject must not count.
                # Dropping the partner's "not" is not a denial, so it is not logged.
                logger.info(
                    "embodiment_speech_partner_denial_posted convo=%s overlap=%.2f",
                    convo_id,
                    score,
                )
            # The partner's line Orion is replying to is the prior last message
            # (turn-taking above already confirmed it isn't Orion's own); empty
            # when Orion is opening the conversation.
            # partner_prompt_text already computed above for the exhausted-key gate.
            exchange_correlation_id = await self._publish_conversation_memory(
                convo_id=convo_id, other=convo.get("other"),
                prompt_text=partner_prompt_text, response_text=reply,
            )
            if exchange_correlation_id and convo_id == getattr(self, "_active_conversation_id", None):
                # Last exchange wins -- a single representative cross-reference
                # for the eventual per-conversation journal entry (see
                # _journal_from_perception/_maybe_journal_episode).
                self._active_conversation_last_correlation_id = exchange_correlation_id
            if not messages:
                # Opened the conversation; don't re-open on a later empty transcript.
                self._opened_conversations.add(convo_id)
            self._abandon_own_utterances[convo_id] = (
                int(self._abandon_own_utterances.get(convo_id, 0)) + 1
            )
            town = getattr(self, "_town", None)
            if town is not None:
                town.note_utterance()
            # Record Orion's contribution so the journal gate sees a real exchange
            # when this conversation later completes.
            if convo_id == getattr(self, "_active_conversation_id", None):
                self._active_conversation_utterances = (
                    getattr(self, "_active_conversation_utterances", 0) + 1
                )
            return reply
        finally:
            self._speaking_conversations.discard(convo_id)

    async def _request_utterance(
        self, prompt: str, *, correlation_id: str, convo_id: Optional[str] = None,
        participant_continuity: Optional[str] = None,
    ) -> str:
        """Generate a town utterance. Dispatcher: prefer grounded_small on the chat
        cortex rail; fall back to quick on timeout/error/empty. Fail-open -> ''.

        Hub HTTP is intentionally avoided here — ``mode=orion`` on the hub often
        falls through to the full brain/appraisal stack and can block town turns
        for minutes.
        """
        if getattr(self._settings, "speech_unified_enabled", False):
            try:
                grounded = await self._request_utterance_cortex(
                    prompt,
                    correlation_id=correlation_id,
                    verb="chat_general",
                    # chat is Juniper's reserved Hub lane; see scripts/check_chat_route_poachers.py
                    lane=str(getattr(self._settings, "speech_hub_llm_route", "quick") or "quick"),
                    hub_chat_lane="grounded_small",
                    timeout_sec=float(self._settings.unified_timeout_sec),
                    participant_continuity=participant_continuity,
                )
                # Junk ("[]", error text) falls through to the quick path, not a skipped turn.
                if is_injectable(grounded):
                    return grounded
            except Exception as exc:
                logger.info(
                    "embodiment_speech_grounded_fallback reason=%s corr=%s",
                    type(exc).__name__, correlation_id,
                )
        return await self._request_utterance_quick(
            prompt, correlation_id=correlation_id, participant_continuity=participant_continuity,
        )

    async def _request_utterance_cortex(
        self,
        prompt: str,
        *,
        correlation_id: str,
        verb: str,
        lane: str,
        hub_chat_lane: str,
        timeout_sec: float,
        participant_continuity: Optional[str] = None,
    ) -> str:
        """Cortex-exec RPC for town speech with grounded_small surface context."""
        from orion.cognition.cortex_payload_extract import extract_cortex_answer_text
        from orion.cognition.plan_loader import build_plan_for_verb
        from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest

        plan = build_plan_for_verb(verb, mode=lane)
        # Also set here (not just surface_context.surface below) so
        # chat_general.j2's metadata.get("surface") check -- the same key
        # chat_quick.j2 reads -- fires correctly if this grounded path is ever
        # enabled (EMBODIMENT_SPEECH_UNIFIED_ENABLED); surface_context is a
        # separate dict this producer also happens to set, not something
        # chat_general.j2's ai-town framing block actually reads.
        metadata = {"correlation_id": correlation_id, "mind_enabled": True, "surface": "aitown"}
        if participant_continuity:
            # Read by chat_general.j2's aitown_participant_continuity block (mirrors
            # chat_quick.j2's -- see _fetch_participant_continuity's docstring).
            metadata["aitown_participant_continuity"] = participant_continuity
        req = PlanExecutionRequest(
            plan=plan,
            args=PlanExecutionArgs(
                request_id=correlation_id,
                trigger_source=self._settings.service_name,
                extra={"lane": lane, "llm_route": lane},
            ),
            context={
                "user_message": prompt,
                "metadata": metadata,
                "surface_context": {
                    "hub_chat_lane": hub_chat_lane,
                    "surface": "aitown",
                },
            },
        )
        reply_channel = f"{self._settings.cortex_result_prefix}:{uuid4()}"
        env = BaseEnvelope(
            kind=req.kind,
            source=self._service_ref(),
            correlation_id=correlation_id,
            reply_to=reply_channel,
            payload=req.model_dump(mode="json"),
        )
        msg = await self._bus.rpc_request(
            self._settings.cortex_request_channel,
            env,
            reply_channel=reply_channel,
            timeout_sec=timeout_sec,
        )
        decoded = self._bus.codec.decode(msg.get("data"))
        if not decoded.ok:
            return ""
        payload = decoded.envelope.payload
        result = payload.get("result") if isinstance(payload, dict) else None
        text = extract_cortex_answer_text(result if isinstance(result, dict) else (payload or {}))
        return str(text or "")

    async def _request_utterance_quick(
        self, prompt: str, *, correlation_id: str, participant_continuity: Optional[str] = None,
    ) -> str:
        """Reuse the cortex exec rail to generate an utterance. Fail-open -> ''."""
        from orion.cognition.cortex_payload_extract import extract_cortex_answer_text
        from orion.cognition.plan_loader import build_plan_for_verb
        from orion.schemas.cortex.schemas import PlanExecutionArgs, PlanExecutionRequest

        try:
            plan = build_plan_for_verb(self._settings.speech_verb, mode=self._settings.speech_lane)
            # chat_quick.j2 reads this to know it's embodied in ai-town right now
            # (vs. a direct hub conversation with Juniper) -- without it, ai-town
            # dialogue and hub chat looked identical to the template, so ai-town
            # banter bled into hub responses with no framing at all.
            metadata = {"correlation_id": correlation_id, "surface": "aitown"}
            if participant_continuity:
                # ctx["metadata"] is passed through to Jinja rendering verbatim
                # (executor.py's _render_prompt does render_ctx = ctx.copy()),
                # so chat_quick.j2 can read this as metadata.aitown_participant_continuity
                # with zero orion-cortex-exec changes -- same pattern
                # orion/journaler's journal_compose_prompt.j2 already uses.
                metadata["aitown_participant_continuity"] = participant_continuity
            req = PlanExecutionRequest(
                plan=plan,
                args=PlanExecutionArgs(
                    request_id=correlation_id,
                    trigger_source=self._settings.service_name,
                    # "lane" is cognition-mode metadata only (build_plan_for_verb's
                    # mode= param); "llm_route" is what orion-cortex-exec's executor
                    # actually reads as the gateway route override -- this was
                    # previously missing here, so EMBODIMENT_SPEECH_LANE never
                    # actually changed which gateway route town speech used; the
                    # live "quick" behavior came entirely from cortex-exec's own
                    # per-verb default mapping, coincidentally matching.
                    extra={"lane": self._settings.speech_lane, "llm_route": self._settings.speech_quick_llm_route},
                ),
                context={"user_message": prompt, "metadata": metadata},
            )
            reply_channel = f"{self._settings.cortex_result_prefix}:{uuid4()}"
            env = BaseEnvelope(
                kind=req.kind,
                source=self._service_ref(),
                correlation_id=correlation_id,
                reply_to=reply_channel,
                payload=req.model_dump(mode="json"),
            )
            msg = await self._bus.rpc_request(
                self._settings.cortex_request_channel,
                env,
                reply_channel=reply_channel,
                timeout_sec=float(self._settings.speech_timeout_sec),
            )
            decoded = self._bus.codec.decode(msg.get("data"))
            if not decoded.ok:
                return ""
            payload = decoded.envelope.payload
            result = payload.get("result") if isinstance(payload, dict) else None
            text = extract_cortex_answer_text(result if isinstance(result, dict) else (payload or {}))
            return str(text or "")
        except Exception:
            logger.exception("embodiment_speech_rpc_failed corr=%s", correlation_id)
            return ""

    def _inject_utterance(self, own_player_id: str, conversation_id: str, text: str) -> None:
        """Inject an utterance into the AI Town conversation (startTyping -> writeMessage).

        Input/mutation names follow the AI Town canonical schema (upstream not
        vendored here). See TODO on the input constants above.

        CRITICAL (the "void" fix): the engine only advances conversation state
        (``conversation.lastMessage`` + ``numMessages``) — which a partner agent's
        tick reads to decide it's their turn — on a valid ``finishSendingMessage``
        input carrying a numeric ``timestamp`` (ms), NOT ``messageUuid``.

        ``messages:writeMessage`` already enqueues that ``finishSendingMessage``
        server-side with ``timestamp: Date.now()`` (see upstream ``convex/messages.ts``),
        so we do NOT send a second one from here. Doing so previously (a) double-counted
        ``numMessages`` for Orion's turns and, when sent with the wrong args
        (``messageUuid`` and no ``timestamp``), (b) poisoned the shared engine: the
        malformed input built ``lastMessage={author}`` with no timestamp, which fails
        the ``serializedConversation`` validator in ``saveWorld`` and crashes every
        ``runStep`` — freezing the whole town until the stale input backlog was purged.
        """
        message_uuid = str(uuid4())
        wid = self._world_id or None
        aitown_client.send_input(
            name=START_TYPING_INPUT,
            args={"playerId": own_player_id, "conversationId": conversation_id, "messageUuid": message_uuid},
            world_id=wid,
        )
        # writeMessage writes the row AND enqueues the canonical finishSendingMessage
        # (with a numeric timestamp) itself — this single call advances the turn.
        aitown_client.convex_mutation(
            WRITE_MESSAGE_MUTATION,
            {
                "worldId": self._world_id,
                "conversationId": conversation_id,
                "messageUuid": message_uuid,
                # Deployed messages:writeMessage validator requires `playerId` (not `author`).
                "playerId": own_player_id,
                "text": text,
            },
        )
