# services/orion-hub/scripts/websocket_handler.py
from __future__ import annotations

import asyncio
from time import perf_counter
import base64
import contextlib
import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, get_args
from weakref import WeakKeyDictionary

from fastapi import WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from scripts.settings import settings
from scripts.docker_caller_guard import is_docker_network_caller
from scripts.cortex_request_builder import (
    is_third_party_room,
    HubRequestValidationError,
    build_chat_request,
    build_continuity_messages,
    validate_single_verb_override,
)
from scripts.biometrics_cache import BiometricsCache
from scripts.chat_history import (
    build_chat_history_envelope,
    publish_chat_history,
    build_chat_turn_envelope,
    publish_social_room_turn,
    publish_chat_turn,
    select_reasoning_trace_for_history,
)
from scripts import carried_words
from scripts.chat_history_rehydrate import (
    append_live_assistant_reply,
    blend_history_with_other_chats,
    merge_live_lines,
    trim_history_window,
)
from scripts.social_room import (
    apply_social_memory_summary_to_payload,
    hub_direct_room_identity,
    is_social_room_payload,
    social_room_client_meta,
)
from scripts import social_room_inspection_cache
from scripts.cortex_chat_display import hub_effective_chat_text
from orion.rest_mode.notes import note_meta as rest_note_meta
from scripts.outreach_provenance import reply_stamp_for_session
from scripts.orion_day_order import DurableRunsClient
from scripts.utils import split_sentences
from scripts.turn_cancel import cancel_in_flight_turn
from scripts.turn_lanes import (
    STILL_ANSWERING_KEY,
    ConnectionLanes,
    Lane,
    LaneMessage,
    TurnSocket,
    lane_for_label,
    lane_for_message,
)
from scripts.settings import settings
from scripts.trace_payloads import extract_agent_trace_payload
from scripts.voice_stt_errors import (
    build_audio_debug,
    empty_transcript_error_message,
    sanitize_client_audio_meta,
)
from scripts.autonomy_payloads import extract_autonomy_payload, log_autonomy_payload_extraction
from scripts.workflow_payloads import extract_workflow_payload
from scripts.mutation_cognition_context import build_mutation_cognition_context
from scripts.presence_session import inject_session_presence
from scripts import chat_turn_affect
from scripts.autopilot_lines import autopilot_lines
from scripts import car_door
from scripts import durable_chat_delivery
from scripts import explore_talk
from scripts import interjections
from scripts.pr_review_claim_chat import match_pr_review_claim
from scripts.continuer import continuers, speech_end_of, spoken_surface
from scripts.substrate_effect_pipeline import run_substrate_effect_pipeline
from scripts.repair_pressure_wiring import attach_repair_pressure_contract
from scripts.warm_start import mini_personality_summary
from orion.schemas.carried import CARRIED_KEY
from orion.schemas.cortex.contracts import CortexChatRequest, CortexChatResult
from orion.schemas.listener import ListenerV1, juniper_alone
from orion.schemas.metacognitive_trace import MetacognitiveTraceV1
from orion.schemas.situation import SurfaceContextV1
from orion.schemas.thought import refusal_words
from orion.schemas.tts import TTSRequestPayload, TTSResultPayload, STTRequestPayload, STTResultPayload
from orion.cognition.verb_activation import is_active
from orion.common_ground.fence import turn_listener
from orion.core.bus import not_kept
from orion.hub import quick_ack
from orion.hub.runtime_activity import get_runtime_activity

logger = logging.getLogger("orion-hub.ws")

# The turns each live WS connection currently owns, keyed by a per-connection id
# (NOT session_id — session_id is persisted client-side in localStorage and shared
# across every browser tab on the same origin, so keying on it would let a "stop"
# click in one tab cancel another tab's turn). The HTTP cancel endpoint
# (api_routes.api_chat_turn_cancel) and the car's quiet clock look a connection up
# here. An entry stays until the connection's last turn is over, also after the
# page has gone.
_ACTIVE_TURNS_BY_CONNECTION: Dict[str, ConnectionLanes] = {}


def longest_live_turn_sec() -> float:
    """The longest a live turn can take from her clip to the first word of the answer: every wait Hub itself puts a limit
    on, added up. The motor's limit is nearly all of it. The car listens this long (orion-body-runtime app/talk_once.py)."""
    return (float(settings.HUB_STT_TIMEOUT_SEC) + settings.PRE_TURN_APPRAISAL_TIMEOUT_MS / 1000.0 + float(settings.TIMEOUT_SEC)
            + float(settings.HUB_HARNESS_GOVERNOR_RPC_MAX_WAIT_SEC) + float(settings.HUB_TTS_TIMEOUT_SEC))


def _durable_chat_stores() -> Dict[str, Any]:
    """What a durable chat message needs beside the bus: Hub's database pool and durable-runs' HTTP API."""
    import scripts.main

    app = getattr(scripts.main, "app", None)
    return {"pool": getattr(getattr(app, "state", None), "memory_pg_pool", None),
            "runs": DurableRunsClient(settings.HUB_CURIOSITY_DURABLE_RUNS_URL)}


def _hub_source() -> Any:
    from orion.core.bus.bus_schemas import ServiceRef

    return ServiceRef(name=settings.SERVICE_NAME, node=settings.NODE_NAME, version=settings.SERVICE_VERSION)


def _from_the_game_page(data: Dict[str, Any]) -> bool:
    surface = data.get("surface_context")
    return isinstance(surface, dict) and surface.get("surface") == "retro"


def _durable_chat_applies(*, data: Dict[str, Any], bus: Any, speaker: Optional[str], connection_id: str, no_write: bool,
                          session_id: Any) -> bool:
    """Juniper's own browser turn, on a Hub that can run it durably. Guests, the car, the game page and turns that
    save nothing stay on live chat."""
    import scripts.main

    surface = data.get("surface_context")
    if not (bus and session_id and not no_write and speaker == "juniper"
            and not explore_talk.is_car_socket(connection_id)
            and not (isinstance(surface, dict) and surface.get("surface") == "retro")):
        return False
    served = getattr(getattr(scripts.main, "curiosity_investigation", None), "chat_turns_served", False) is True
    if served and _durable_chat_stores()["pool"] is not None:
        return True
    # Her own message, on the path a restart kills. Without this line only a missing reply_run_id would show it.
    logger.warning("durable_chat_not_used session=%s reason=%s", session_id, "no_database" if served else "turns_not_served")
    return False


async def cancel_turns_for_connection(
    connection_id: str,
    *,
    bus: Any,
    correlation_id: Optional[str] = None,
    client_turn_id: Optional[str] = None,
    reason: str = "user_stop",
) -> List[LaneMessage]:
    """Stop one of `connection_id`'s turns by either id, or all of them when neither is
    given (a page from before lanes cannot say which). Returns the stopped messages,
    [] when nothing matched.
    """
    lanes = _ACTIVE_TURNS_BY_CONNECTION.get(str(connection_id or "").strip())
    if lanes is None:
        return []
    # What waits for its lane now: a resumed one has a run to end although its turn never started here.
    unjoined = [m for lane in lanes.lanes.values() for m in lane.waiting if m.resume is not None]

    async def _cancel(corr: str, kind: str) -> None:
        if await durable_chat_delivery.stop_message(corr, bus=bus, **_durable_chat_stores()):
            return
        await cancel_in_flight_turn(bus=bus, correlation_id=corr, kind=kind, reason=reason)

    stopped = await lanes.stop(_cancel, correlation_id=correlation_id, client_turn_id=client_turn_id)
    for message in stopped:
        if message.asked_to:
            _keep_task(asyncio.create_task(interjections.withdraw(message, bus=bus, settings=settings)))
    for message in unjoined:
        if message in stopped:
            await durable_chat_delivery.stop_unjoined(message.resume, bus=bus, **_durable_chat_stores())
    return stopped


class _BrowserPage:
    """One browser page as a durable message sees it (durable_chat_delivery.ChatPage)."""

    def __init__(self, socket: TurnSocket, cache: Optional[BiometricsCache]) -> None:
        self._socket, self._cache = socket, cache

    @property
    def open(self) -> bool:
        return self._socket.open

    async def send(self, frame: Dict[str, Any]) -> bool:
        return await self._socket.send_json(await _with_biometrics(frame, cache=self._cache))


def _restored_line(history: List[Dict[str, Any]], brief: Any) -> Optional[Dict[str, Any]]:
    """Her message as _rehydrate_connection_history put it back: its row is saved, so its reply is in the list too."""
    for item in history:
        said = str(item.get("content") or "").strip()    # a message its turn read while it ran stands under it (interjections.py)
        if item.get("role") == "user" and (said == brief.message.strip() or said.startswith(brief.message.strip() + "\n\n")):
            with contextlib.suppress(ValueError):
                if abs((datetime.fromisoformat(str(item.get("ts"))) - brief.sent_at).total_seconds()) < 2:
                    return item
    return None


# Spoken messages that were heard and then lost, because the socket dropped while they waited behind another turn: thread
# -> what to say about each. She heard the chime, so a page of the thread says that no answer comes. An entry stays
# until a page says it showed it: a send into a socket that is already dead looks like a good one.
_UNANSWERED_VOICE: Dict[str, List[Dict[str, Any]]] = {}
_UNANSWERED_VOICE_MAX = 32
# Connections that said in their hello that they can show one. The game page is in her thread too, and can not.
_SHOWS_UNANSWERED_VOICE: set = set()


def _keep_unanswered_voice(message: LaneMessage, *, connection_id: str) -> None:
    session_id = str(message.data.get("session_id") or "").strip()
    if not message.words or not session_id:
        return
    _UNANSWERED_VOICE.setdefault(session_id, []).append({
        "id": str(uuid.uuid4()), "client_turn_id": message.client_turn_id, "text": message.words,
        "heard_at": message.received_at})
    while sum(map(len, _UNANSWERED_VOICE.values())) > _UNANSWERED_VOICE_MAX:
        _drop_unanswered_voice([min((m for kept in _UNANSWERED_VOICE.values() for m in kept), key=lambda m: m["heard_at"])["id"]])
    # A page of the thread that is open already (she spoke at the car, or the page came back before Hub saw it go).
    others = [cid for cid in explore_talk.browser_connections(session_id)
              if cid != connection_id and cid in _SHOWS_UNANSWERED_VOICE and cid in _ACTIVE_TURNS_BY_CONNECTION]
    if others:
        _keep_task(asyncio.create_task(_tell_unanswered_voice(session_id, _ACTIVE_TURNS_BY_CONNECTION[others[-1]].tell)))


def _drop_unanswered_voice(ids: Any) -> None:
    gone = {str(i) for i in ids} if isinstance(ids, list) else set()
    for session_id, kept in list(_UNANSWERED_VOICE.items()):
        left = [m for m in kept if m["id"] not in gone]
        if left:
            _UNANSWERED_VOICE[session_id] = left
        else:
            del _UNANSWERED_VOICE[session_id]


async def _tell_unanswered_voice(session_id: Any, send: Callable[[Dict[str, Any]], Any]) -> None:
    kept = _UNANSWERED_VOICE.get(str(session_id or "").strip())
    if not kept:
        return
    try:
        await send({"kind": "voice_unanswered", "messages": list(kept)})
    except Exception:  # noqa: BLE001 -- that page went too: the next one says it
        logger.info("voice_unanswered_not_sent session_id=%s", session_id, exc_info=True)


async def _safe_ws_send_json(websocket: WebSocket, payload: Any) -> bool:
    """Send JSON only if the socket is still open; avoids RuntimeError after client disconnect."""
    if websocket.client_state != WebSocketState.CONNECTED:
        logger.warning(
            "ws_send_json_skipped reason=not_connected client_state=%s application_state=%s",
            websocket.client_state,
            getattr(websocket, "application_state", None),
        )
        return False
    try:
        await websocket.send_json(payload)
        return True
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "send" in msg and ("close" in msg or "disconnect" in msg or "not connected" in msg):
            logger.warning("ws_send_json_skipped runtime_error=%s", exc)
            return False
        raise


def _drop_history_item(history: List[Dict[str, Any]], item: Dict[str, Any]) -> None:
    """Take one message back out of the shared history: that very item, not the last one, because
    another lane may have added to the list since."""
    for index in range(len(history) - 1, -1, -1):
        if history[index] is item:
            del history[index]
            return


def _thought_debug_enabled() -> bool:
    return str(os.getenv("DEBUG_THOUGHT_PROCESS", "false")).strip().lower() in {"1", "true", "yes", "on"}


def _debug_len(value: Any) -> int:
    return len(str(value or ""))


def _debug_snippet(value: Any, max_len: int = 200) -> str:
    text = str(value or "").strip()
    if len(text) <= max_len:
        return text
    return f"{text[:max_len]}…"


def _preview_text(value: str | None, limit: int = 220) -> str:
    if not value:
        return ""
    return repr(_log_head(value, limit))


def _log_head(words: str | None, limit: int) -> str:
    """The start of somebody's words for a log line. Nothing of a turn that is not kept."""
    return "" if not_kept.nothing_is_kept() else (words or "")[:limit]


def _coerce_metacog_trace(trace: Any) -> Optional[MetacognitiveTraceV1]:
    if isinstance(trace, MetacognitiveTraceV1):
        return trace
    if isinstance(trace, dict):
        try:
            return MetacognitiveTraceV1.model_validate(trace)
        except Exception:
            return None
    return None


#________________________
# store chat turns
#________________________

def _normalize_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
    return default


async def _apply_hub_direct_social_room_mode(data: Dict[str, Any]) -> Dict[str, Any]:
    """Populate chat_profile/continuity fields for the Hub UI's own social_room toggle.

    Hub-local only: does not invoke external room delivery or third-party chat bridges.
    Mirrors the social-memory prefetch pattern (identity + GET /summary) but stops at
    build_chat_request() — reply delivery stays in the Hub websocket UI.

    The write-back half (publish_social_room_turn -> orion-sql-writer ->
    orion-social-memory) fires automatically off chat_profile=="social_room".
    """
    if str(data.get("social_room_mode") or "").strip().lower() != "hub_direct":
        return data
    identity = hub_direct_room_identity(data.get("user_id"))
    enriched = dict(data)
    enriched["chat_profile"] = "social_room"
    enriched["social_room_mode"] = "hub_direct"
    enriched.setdefault("external_room", identity["external_room"])
    enriched.setdefault("external_participant", identity["external_participant"])
    posture = str(data.get("social_redaction_posture") or "").strip().lower()
    if posture in ("strict", "relaxed"):
        enriched["social_redaction_posture"] = posture
    try:
        from scripts.api_routes import _fetch_social_memory

        summary = await _fetch_social_memory(
            "/summary",
            {
                "platform": identity["external_room"]["platform"],
                "room_id": identity["external_room"]["room_id"],
                "participant_id": identity["external_participant"]["participant_id"],
            },
        )
    except Exception as exc:
        logger.warning("hub_direct_social_memory_fetch_failed error=%s", exc)
        return enriched
    return apply_social_memory_summary_to_payload(enriched, summary)


def _log_hub_route_decision(
    *,
    corr_id: str,
    session_id: str,
    route_debug: Dict[str, Any],
    user_prompt: str,
) -> None:
    emitted_mode = route_debug.get("mode")
    emitted_verb = route_debug.get("verb")
    effective_verb = emitted_verb
    if not effective_verb and emitted_mode not in {"agent", "council"}:
        effective_verb = "chat_general"
    summary = {
        "corr_id": corr_id,
        "session_id": session_id,
        "selected_ui_route": route_debug.get("selected_ui_route"),
        "emitted_mode": emitted_mode,
        "emitted_verb": emitted_verb,
        "effective_verb": effective_verb,
        "emitted_options": route_debug.get("options") or {},
        "packs": route_debug.get("packs") or [],
        "force_agent_chain": bool(route_debug.get("force_agent_chain")),
        "supervised": bool(route_debug.get("supervised")),
        "diagnostic": bool(route_debug.get("diagnostic")),
        "last_user_head": _log_head(user_prompt, 120),
    }
    logger.info("hub_route_egress %s", json.dumps(summary, sort_keys=True, default=str))




def _truncate_text(value: Any, limit: int = 800) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def _compact_council_debug(payload: Dict[str, Any] | None) -> Dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None

    opinions_out = []
    opinions = payload.get("opinions")
    if isinstance(opinions, list):
        for item in opinions[:12]:
            if not isinstance(item, dict):
                continue
            opinions_out.append({
                "agent_name": _truncate_text(item.get("agent_name") or item.get("name") or "unknown", 80),
                "confidence": item.get("confidence"),
                "text": _truncate_text(item.get("text") or "", 800),
            })

    verdict_out = {}
    verdict = payload.get("verdict")
    if isinstance(verdict, dict):
        verdict_out = {
            "action": verdict.get("action"),
            "reason": _truncate_text(verdict.get("reason") or "", 500),
            "constraints": verdict.get("constraints") if isinstance(verdict.get("constraints"), dict) else {},
        }

    blink_out = {}
    blink = payload.get("blink")
    if isinstance(blink, dict):
        blink_out = {
            "proposed_answer": _truncate_text(blink.get("proposed_answer") or "", 500),
            "scores": blink.get("scores") if isinstance(blink.get("scores"), dict) else {},
        }

    if not opinions_out and not verdict_out and not blink_out:
        return None
    return {"opinions": opinions_out, "verdict": verdict_out, "blink": blink_out}


def _extract_council_debug_from_result(resp: CortexChatResult) -> Dict[str, Any] | None:
    if not resp or not getattr(resp, "cortex_result", None):
        return None

    cr = resp.cortex_result
    recall_debug = cr.recall_debug if isinstance(cr.recall_debug, dict) else {}
    metadata = cr.metadata if isinstance(cr.metadata, dict) else {}

    for candidate in (
        recall_debug.get("council_debug"),
        metadata.get("council"),
        metadata.get("council_debug"),
    ):
        compact = _compact_council_debug(candidate if isinstance(candidate, dict) else None)
        if compact:
            return compact

    steps = cr.steps if isinstance(cr.steps, list) else []
    for step in reversed(steps):
        step_result = getattr(step, "result", None)
        if not isinstance(step_result, dict):
            continue
        council_payload = step_result.get("CouncilService")
        if not isinstance(council_payload, dict):
            continue
        compact = _compact_council_debug(council_payload.get("debug_compact") if isinstance(council_payload.get("debug_compact"), dict) else council_payload)
        if compact:
            return compact

    return None

def _schedule_publish(coro: asyncio.Future, label: str) -> None:
    task = asyncio.create_task(coro)

    def _log_result(t: asyncio.Task) -> None:
        try:
            t.result()
        except Exception as exc:
            logger.warning("Failed to publish %s: %s", label, exc, exc_info=True)

    task.add_done_callback(_log_result)


def _rec_tape_req(
    *,
    corr_id: str,
    session_id: Optional[str],
    mode: str,
    use_recall: bool,
    recall_profile: Optional[str],
    user_head: str,
    no_write: bool,
) -> None:
    if not settings.HUB_DEBUG_RECALL:
        return
    logger.info(
        "REC_TAPE REQ corr_id=%s sid=%s mode=%s recall=%s profile=%s user_head=%r no_write=%s",
        corr_id,
        session_id,
        mode,
        use_recall,
        recall_profile,
        user_head,
        no_write,
    )


def _rec_tape_rsp(
    *,
    corr_id: str,
    memory_used: bool,
    recall_count: int,
    backend_counts: Dict[str, Any] | None,
    memory_digest: Optional[str],
) -> None:
    if not settings.HUB_DEBUG_RECALL:
        return
    digest_chars = len(memory_digest or "")
    logger.info(
        "REC_TAPE RSP corr_id=%s memory_used=%s digest_chars=%s recall_count=%s backend_counts=%s",
        corr_id,
        memory_used,
        digest_chars,
        recall_count,
        backend_counts or {},
    )


def _build_prompt_with_history(
    history: List[Dict[str, Any]],
    user_text: str,
    turns: int,
    max_chars: int,
) -> str:
    """Build a single prompt string that includes the last N turns as plain text.

    This is intentionally *Hub-side only* and does not require any schema changes.

    Notes:
      - "turns" means userassistant pairs; we keep up to 2*turns messages.
      - We exclude system messages (the backend already has its own system prompt).
    """
    msgs = [m for m in history if m.get("role") in ("user", "assistant")]

    # "turns" = userassistant pairs -> 2*turns messages
    tail = msgs[-2 * max(0, int(turns)) :] if turns else []

    lines: List[str] = []
    for m in tail:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        speaker = "You" if role == "user" else "Orion"
        # Avoid accidental mega-prompts if something goes sideways
        if len(content) > 6000:
            content = content[:6000].rstrip() + " …"

        lines.append(f"{speaker}: {content}")

    base_user = (user_text or "").strip()
    if not lines:
        return base_user

    header = "Conversation context (most recent last):"

    def _compose(ls: List[str]) -> str:
        ctx = "\n".join(ls).strip()
        return f"{header}\n{ctx}\n\nYou: {base_user}\nOrion:"

    prompt = _compose(lines)

    # Trim oldest context lines until we fit under max_chars
    if max_chars and max_chars > 0:
        while len(prompt) > max_chars and lines:
            lines.pop(0)
            prompt = _compose(lines)

    return prompt



async def _with_biometrics(
    payload: Dict[str, Any],
    *,
    cache: Optional[BiometricsCache],
) -> Dict[str, Any]:
    """No longer attaches a `biometrics` key.

    This used to enrich every outgoing websocket message with a cache snapshot
    (lock acquisition + dict copies + per-node snapshot construction, every
    call) for the client's `updateBiometricsPanel()`/`d.biometrics` reader.
    That reader -- and the `#biometricsPanel` widget it drove -- was removed
    in the same change that stopped attaching this key: `rg -n '\\.biometrics\\b'
    services/orion-hub/static/js/` has zero matches. `biometrics-view.js`'s
    replacement (the EKG-card preview + modal) polls `/api/biometrics/preview/*`
    over plain HTTP instead, so nothing on the client reads this field anymore.

    Kept as a passthrough rather than removed outright, and `cache` kept
    unused rather than threaded out: this function is still called at 20+
    sites across this module, several through multi-level parameter passing
    (e.g. `drain_queue`) -- unwinding that threading is a separate, larger,
    real-time-path-risk cleanup better done as its own change, not folded
    into a widget swap. `biometrics_heartbeat`, the one caller whose entire
    job was this enrichment (a periodic `{"biometrics_tick": True}` push with
    no other purpose), was fully removed in this same change instead, since
    keeping an infinite per-connection send loop running for a payload key
    nobody reads is not a defensible passthrough.
    """
    return dict(payload)


async def _rehydrate_connection_history(
    history: List[Dict[str, Any]], *, session_id: Any
) -> int:
    """Restore this socket's conversation context from persisted turns.

    Best-effort: a failure here leaves the pre-existing behaviour (start cold),
    so it can never break a connection.
    """
    try:
        from scripts.chat_history_rehydrate import rehydrate_history

        return await rehydrate_history(
            history,
            session_id=session_id,
            max_turns=int(getattr(settings, "HUB_CONTEXT_TURNS", 10)),
            max_age_hours=float(getattr(settings, "HUB_HISTORY_REHYDRATE_MAX_AGE_HOURS", 48.0)),
            enabled=bool(getattr(settings, "HUB_HISTORY_REHYDRATE_ENABLED", True)),
            side_exchange_max=int(getattr(settings, "HUB_HISTORY_SIDE_EXCHANGE_MAX", 3) or 0),
            # 0 means "do not trim" (render_side_exchange_block trims only when > 0).
            side_exchange_trim_chars=int(getattr(settings, "HUB_HISTORY_SIDE_EXCHANGE_TRIM_CHARS", 300)),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("history_rehydrate_failed session=%s err=%s", session_id, exc)
        return 0


async def _thread_for_the_car(history: List[Dict[str, Any]], *, session_id: Any, connection_id: str, turns: int) -> List[Dict[str, Any]]:
    """What was said before, for a turn from the car. The car speaks into her browser's thread, but each press of Talk has
    a new socket, and none of the car's sockets hears what the browser's says. So the thread is read back for every turn.
    This socket's own lines that have no row yet stay. Returned: her messages that another socket is still answering. They
    are for this one turn only: that socket does not tell this one when such a message is answered or taken back."""
    thread = history[:1]
    if await _rehydrate_connection_history(thread, session_id=session_id):
        merge_live_lines(thread, history[1:], own=True)
        history[:] = thread
    trim_history_window(history, turns)
    return [item for other, lanes in list(_ACTIVE_TURNS_BY_CONNECTION.items()) if other != connection_id
            for item in lanes.being_answered(session_id)]


def _tell_open_pages(history: List[Dict[str, Any]], her_item: Dict[str, Any], *, session_id: Any, turns: int) -> None:
    """A turn from the car is over: the open pages of the thread know of it too. A page reads the thread only when it
    connects, so her next typed message would otherwise go out without what was just said at the car."""
    said = [{k: v for k, v in item.items() if k != STILL_ANSWERING_KEY}
            for item in history if item is her_item or (item.get("role") == "assistant" and item.get("turn_id") == her_item["turn_id"])]
    for other in explore_talk.browser_connections(session_id):
        page = _ACTIVE_TURNS_BY_CONNECTION.get(other)
        if page is not None:
            merge_live_lines(page.history, said)
            trim_history_window(page.history, turns)


async def drain_queue(
    websocket: WebSocket,
    queue: asyncio.Queue,
    cache: Optional[BiometricsCache],
    *,
    connection_id: Optional[str] = None,
):
    try:
        while websocket.client_state.name == "CONNECTED":
            msg = await queue.get()
            may_say = msg.pop("may_say", None) if isinstance(msg, dict) else None
            if may_say is not None and not may_say():    # who hears it can change while it waits here
                queue.task_done()
                continue
            # voice.tts.done says synthesis finished; nothing said when the
            # audio actually left the socket. That gap -- a shared queue this
            # connection also drains notifications/outreach/room-relay through,
            # plus a single ~600KB base64 send -- was completely dark while
            # diagnosing a "text is on screen, no speech" report on 2026-09-02,
            # so the only honest answer was "the server logged a successful
            # send". These two lines make the next occurrence measurable
            # instead of inferred.
            audio_len = len(msg.get("audio_response") or "") if isinstance(msg, dict) else 0
            queued_at = perf_counter()
            try:
                await websocket.send_json(await _with_biometrics(msg, cache=cache))
            except WebSocketDisconnect:
                break
            if audio_len:
                logger.info(
                    "voice.tts.sent audio_b64_len=%d send_ms=%.1f queue_depth_after=%d",
                    audio_len,
                    (perf_counter() - queued_at) * 1000.0,
                    queue.qsize(),
                )
                # Quiet does not start here. Hub finishing the send is not the
                # speaker finishing. The Pi reports aplay's result as
                # playback_done, and that is what arms the clock.
            queue.task_done()
            await asyncio.sleep(0.01)
    except asyncio.CancelledError:
        pass
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error(f"drain_queue error: {e}", exc_info=True)

def extract_unified_turn_final_text(frames: list[dict]) -> Optional[str]:
    """Pulls the real assistant reply text out of a run_unified_turn()
    frame list, for the orion-lane TTS trigger below.

    Deliberately the "final" frame's `llm_response` ONLY -- not a
    turn_error frame's `partial_draft`. A partial draft is real
    assistant-authored text (the browser does render it as an Orion
    bubble), but speaking an error-path partial aloud is a different,
    untested product decision, not folded in here.

    Frame order is not assumed: `_success_frames` in turn_orchestrator.py
    can prepend substrate_appraisal/reflection frames before the final one,
    so this scans for `type == "final"` rather than trusting frames[-1].
    A frame list with no "final" frame (turn_deferred/turn_error/
    turn_degraded-only, or empty) yields None, same as "nothing to speak".
    One exception: when Orion refused the turn and said why, those words are
    their answer, so they are returned (and spoken, and kept in the history).
    """
    for frame in frames:
        if frame.get("type") == "final":
            text = frame.get("llm_response")
            return text if isinstance(text, str) and text.strip() else None
    return refusal_words(frames[-1]) or None if frames else None


def declined(frames: list[dict]) -> bool:
    """Orion said no to the message, with or without words."""
    return bool(frames) and refusal_words(frames[-1]) is not None


def deferred(frames: list[dict]) -> bool:
    """Orion put the message off. Not a stance that failed: that frame has no disposition."""
    return bool(frames) and frames[-1].get("type") == "turn_deferred" and frames[-1].get("disposition") == "defer"


def nothing_to_add(frames: list[dict]) -> bool:
    """The judge said that the quick ack was enough: the page shows a small note, and nothing is spoken."""
    return any(f.get("type") == "final" and f.get("adds_to_first_reply") is False for f in frames)


# Strong references to fire-and-forget TTS synthesis tasks. Review finding,
# 2026-08-27: asyncio holds only a WEAK reference to a running task -- both
# TTS dispatch call sites below discard create_task's return value, which is
# exactly the shape that lets a task be garbage-collected mid-synthesis with
# nothing surfaced (documented asyncio behavior; same class of bug already
# fixed the same way in services/orion-whisper-tts/app/cuda_watchdog.py's
# own _INFLIGHT set, PR #1901, same day). Self-trimming via the done
# callback, so this never grows unbounded.
_TTS_DISPATCH_INFLIGHT: set[asyncio.Task] = set()


def _keep_task(task: asyncio.Task) -> asyncio.Task:
    """asyncio holds a task only weakly: this one runs to its end also when nobody waits for it."""
    _TTS_DISPATCH_INFLIGHT.add(task)
    task.add_done_callback(_TTS_DISPATCH_INFLIGHT.discard)
    return task


def dispatch_tts_reply(
    *,
    text: Optional[str],
    disable_tts: bool,
    tts_client,
    tts_q: asyncio.Queue,
    correlation_id: str,
    session_id: Optional[str],
    lane: str,
    extra_gate: bool = True,
    log_extra: Optional[dict] = None,
    bus: Any = None,
    may_say: Optional[Callable[[], bool]] = None,
) -> bool:
    """Shared TTS gate + fire-and-forget dispatch, used by BOTH the classic
    lane and the orion (unified-turn) lane.

    Review finding, 2026-08-27: before this, each lane hand-rolled its own
    copy of this ~15-line gate. That duplication is exactly the shape that
    produced the bug this whole file's orion-lane TTS wiring fixes in the
    first place -- one lane had the logic, the other didn't, and nothing
    enforced they stay in sync. One shared function means a future change
    to the gate (a rate limit, a content filter, a new condition) cannot be
    applied to one lane and silently forgotten in the other.

    `extra_gate` folds in a lane-specific condition (the classic lane's own
    `not workflow_metadata_only`) without this function needing to know
    what that concept is. `log_extra` lets a caller add lane-specific
    fields to the decision log line (again: classic lane's
    `workflow_metadata_only` value) without hardcoding classic-lane
    vocabulary here.

    ``may_say`` (the car, scripts/car_door.py Voice): asked here, before each part is made, and when it leaves.

    Returns whether a synthesis task was actually dispatched -- the classic
    lane's own tts_debug payload branch needs this to decide whether to
    tell the browser "no voice reply is coming."
    """
    from orion.hub.chat_turn_idempotency import (
        EFFECT_TTS,
        claim_chat_turn_effect_local,
    )

    # .strip() truthiness, not bare truthiness: a whitespace-only string is
    # non-empty (Python truthy) but is not real text to speak. Caught by
    # this module's own tests while unifying the two lanes' gates -- the
    # classic lane's ORIGINAL, pre-existing gate had this same gap (`bool
    # (orion_response_text and ...)` with no strip), just never exercised
    # by a whitespace-only real response. Fixed for both lanes at once here
    # since they now share this one gate.
    has_real_text = bool(text and text.strip())
    will_tts = bool(has_real_text and extra_gate and not disable_tts and tts_client and (may_say is None or may_say()))
    skipped_already_done = False
    # ``bus`` is passed only for a turn that can be delivered twice (durable chat, Patch 2): speech is then
    # claimed once per chat id. Live chat passes none and never touches the claims.
    if bus is not None and will_tts and not claim_chat_turn_effect_local(
        bus,
        effect=EFFECT_TTS,
        chat_correlation_id=correlation_id,
    ):
        will_tts = False
        skipped_already_done = True
    log_fields = {
        "corr": correlation_id,
        "sid": session_id,
        "response_len": len(text or ""),
        "disable_tts": disable_tts,
        "has_tts_client": bool(tts_client),
        "will_tts": will_tts,
        "lane": lane,
    }
    if skipped_already_done:
        log_fields["skipped"] = "already_done"
    if log_extra:
        log_fields.update(log_extra)
    logger.info(
        "voice.tts.decision " + " ".join(f"{k}=%s" for k in log_fields),
        *log_fields.values(),
    )
    if not will_tts:
        return False
    # The page plays a waiting sound until the voice starts. The text can be on screen
    # long before the first clip, so say that a voice is coming, and say when no more
    # clips will come, whichever way synthesis ended.
    tts_q.put_nowait({"kind": "tts_pending", "correlation_id": correlation_id})

    async def _speak_then_say_done() -> None:
        try:
            await run_tts_remote(
                text, tts_client, tts_q,
                correlation_id=correlation_id, session_id=session_id, bus=bus, may_say=may_say,
            )
        finally:
            tts_q.put_nowait({"kind": "tts_finished", "correlation_id": correlation_id})

    _keep_task(asyncio.create_task(_speak_then_say_done()))
    return True


async def synthesize_tts_reply(
    text: str,
    tts_client,
    *,
    timeout_sec: float,
    lane: str,
    correlation_id: str = "-",
    session_id: str = "-",
    chunk_index: int = 0,
    chunk_total: int = 1,
) -> dict:
    """The shared TTS synthesis core: build the request, await `speak()`
    under a timeout, and return a plain dict shaped for merging into
    EITHER a queue message (the WS lane, via `run_tts_remote` below) or an
    HTTP JSON response body (`api_routes.py`'s HTTP-fallback chat route) --
    `{"audio_response":..., "tts_source_text":..., "tts_meta":...}` on
    success, `{"tts_error": "..."}` on failure, `{}` when there is nothing
    to synthesize (no text, or no configured client).

    Review finding, 2026-08-27: the HTTP-fallback fix originally hand-rolled
    a THIRD independent copy of this exact logic -- the same "one lane
    wired, one lane not, nothing keeping them in sync" shape that
    `dispatch_tts_reply` (same file) was built earlier the same day to stop
    happening for the will_tts *gate*. This is that same convergence
    applied to the *synthesis* itself: one place emits
    `voice.tts.start`/`voice.tts.done`/`voice.tts.error`, in one format,
    regardless of which lane calls it.

    Deliberately does NOT own the will_tts gate (disable_tts, tts_client
    truthiness, any lane-specific extra condition) -- that decision differs
    enough in shape between a fire-and-forget WS dispatch and a synchronous
    HTTP await that forcing it into one function added more indirection
    than it removed. Callers gate; this only synthesizes.
    """
    if not text or not text.strip() or not tts_client:
        return {}
    logger.info(
        "voice.tts.start lane=%s corr=%s sid=%s text_len=%d chunk=%d/%d",
        lane,
        correlation_id,
        session_id,
        len(text),
        chunk_index + 1,
        chunk_total,
    )
    try:
        req = TTSRequestPayload(text=text)
        result: TTSResultPayload = await asyncio.wait_for(
            tts_client.speak(req),
            timeout=timeout_sec,
        )
        if not result.audio_b64:
            # Review finding, 2026-08-27: a "successful" call with an empty
            # clip is a silent voice-drop with zero trace otherwise --
            # nothing raised, nothing queued/returned, the UI does nothing.
            # Treated as a real failure, not a quiet no-op.
            logger.warning(
                "voice.tts.empty_result lane=%s corr=%s sid=%s text_len=%d chunk=%d/%d",
                lane,
                correlation_id,
                session_id,
                len(text),
                chunk_index + 1,
                chunk_total,
            )
            return {"tts_error": "TTS returned no audio"}
        logger.info(
            "voice.tts.done lane=%s corr=%s sid=%s text_len=%d chunk=%d/%d "
            "audio_b64_len=%d content_type=%s duration_sec=%s metadata=%s",
            lane,
            correlation_id,
            session_id,
            len(text),
            chunk_index + 1,
            chunk_total,
            len(result.audio_b64),
            result.content_type,
            result.duration_sec,
            result.metadata,
        )
        return {
            "audio_response": result.audio_b64,
            "correlation_id": correlation_id,
            # Not `text` — the UI treats d.text like llm_response and would duplicate the bubble.
            "tts_source_text": text,
            "tts_meta": {
                "content_type": result.content_type,
                "duration_sec": result.duration_sec,
                "metadata": result.metadata,
            },
        }
    except asyncio.TimeoutError:
        err = f"TTS timed out after {timeout_sec}s"
        logger.error("voice.tts.error lane=%s corr=%s sid=%s %s", lane, correlation_id, session_id, err)
        return {"tts_error": err}
    except Exception as e:
        err = str(e) or "TTS synthesis failed"
        logger.error(
            "voice.tts.error lane=%s corr=%s sid=%s %s", lane, correlation_id, session_id, err, exc_info=True
        )
        return {"tts_error": err}


def chunk_text_for_speech(
    text: str,
    *,
    first_chunk_chars: int,
    chunk_chars: int,
) -> list[str]:
    """Split reply text into sentence-aligned chunks for streamed synthesis.

    Measured on the live rail 2026-09-02 (circe, XTTS v2): synthesis is
    almost perfectly linear -- ~0.2s fixed cost plus ~0.33s per second of
    audio produced (real-time factor 0.33, flat from 54 to 814 chars, and
    identical on a P100 and a V100, so this is per-token overhead, not
    something a faster card moves). Two consequences drive this function:

    1. Because RTF < 1, audio renders ~3x faster than it plays. Once
       playback starts, synthesising the REST of the reply concurrently
       with playback can never starve, so the only number that matters for
       how fast Orion feels is the time to the FIRST chunk.
    2. Because the cost is linear in output length, the first chunk should
       be short. A 814-char reply costs ~16s as one blob; its first
       sentence costs ~2s.

    Hence: a deliberately small first chunk (fast start), then a doubling
    ramp up to `chunk_chars` (fewer per-chunk fixed costs, and longer spans
    for XTTS's own prosody). The ramp is what makes a fast start safe --
    chunk k+1 must finish rendering inside chunk k's playback, which at
    RTF 0.33 holds while a chunk stays under ~3x its predecessor. Doubling
    sits inside that bound with margin for a slower card (the P100 is being
    replaced with a T10 on 2026-09-04).

    Known limit: a single unusually long sentence lands in one chunk whole,
    since this never splits mid-sentence. Following a short first chunk that
    can briefly outrun playback and insert a pause. The pause is cosmetic --
    no audio is lost or reordered -- and is still far shorter than the
    17s of silence the single-shot path opened with, so it is not worth
    splitting sentences on clause boundaries to chase.

    Splitting on sentence boundaries only, never mid-sentence: XTTS already
    splits internally on sentences and generates each independently, so
    chunking here reproduces the same audio per sentence -- the joins land
    on pauses that were already there, not inside a phrase.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for sentence in sentences:
        buf.append(sentence)
        buf_len += len(sentence) + 1
        # Ramp the target: each chunk aims for twice the previous one, up to
        # `chunk_chars`. A flat "small first, big rest" pair cannot win here --
        # measured 2026-09-02, dropping the first target to 80 with the second
        # still at 280 starts the voice at 1.95s but then runs DRY for 1.77s,
        # because a ~5s first clip cannot cover a ~7s synthesis of the second.
        # Doubling keeps every step inside the RTF-0.33 headroom while still
        # letting the first chunk be one short sentence.
        target = min(first_chunk_chars * (2 ** len(chunks)), chunk_chars)
        if buf_len >= target:
            chunks.append(" ".join(buf))
            buf, buf_len = [], 0
    if buf:
        chunks.append(" ".join(buf))
    return chunks


# At a door (``may_say``) the car holds one part of a reply at a time. What it holds it can play after somebody else has come, and an older
# car obeys no "drop this". So the next part leaves only when the car has said that it is done with the one before.
_CAR_PARTS: "Dict[Tuple[str, int], asyncio.Future]" = {}
_CAR_PART_WAIT_SEC = 150.0    # the car ends a clip after 120 s (CLIP_MAX_SEC * 4 in its talk_client.py)
_CAR_PART_LOOK_SEC = 0.2    # how long after somebody spoke, or a press of the panel, the car is told to drop it


def _car_part_reported(data: Dict[str, Any]) -> None:
    """playback_done from the car: it played this part to its end, could not play it, or dropped it."""
    index = data.get("chunk_index")
    waits = _CAR_PARTS.get((str(data.get("correlation_id") or ""), index)) if isinstance(index, int) else None
    if waits is not None and not waits.done():
        waits.set_result(str(data.get("reason") or ""))


async def _car_is_done_with(part: Tuple[str, int], may_say: Callable[[], bool]) -> bool:
    """False: the rest of this reply may not be said, or the car dropped this part, or it said nothing in time."""
    waits, until = _CAR_PARTS[part], perf_counter() + _CAR_PART_WAIT_SEC
    while may_say():
        done, _ = await asyncio.wait({waits}, timeout=_CAR_PART_LOOK_SEC)
        if done:
            return waits.result() != "dropped"
        if perf_counter() > until:
            logger.warning("car_part_not_reported corr=%s part=%s", *part)
            return False
    return False


# One reply is spoken to its end before the next one starts. Two lanes can finish
# together, and both push chunks onto the same socket's queue.
_SPEECH_LOCKS: "WeakKeyDictionary[asyncio.Queue, asyncio.Lock]" = WeakKeyDictionary()


async def run_tts_remote(
    text: str,
    tts_client,
    queue: asyncio.Queue,
    *,
    correlation_id: str = "-",
    session_id: str = "-",
    bus: Any = None,
    aside: Optional[str] = None,
    may_say: Optional[Callable[[], bool]] = None,
):
    """Synthesize `text` and push audio onto `queue` for the browser.

    Streams sentence-aligned chunks by default: each chunk is queued the
    moment it is synthesized, so the browser begins speaking chunk 1 while
    chunk 2 is still on the GPU. The frontend needs no change for this --
    `handleTtsFields` already pushes every `audio_response` onto its own
    `audioQueue` and `playAudio`'s `onended` drains it in order, so N
    sequential messages play as one continuous reply.

    ``aside`` ("ack" or "mutter", orion/hub/quick_ack.py) rides on every part: the page drops a mutter that would
    have to wait for another voice, and never takes one for the reply.

    Set HUB_TTS_STREAM_ENABLED=false to fall back to one synthesis of the
    whole reply (the pre-2026-09-02 behavior).

    ``may_say`` (the car, scripts/car_door.py Voice): asked before each part is made, when it leaves, and while the car has it. When the
    answer is no, the car is told to drop the reply (``tts_drop``).
    """
    from orion.hub.chat_turn_idempotency import (
        EFFECT_TTS,
        claim_chat_turn_effect_redis,
        release_chat_turn_effect,
    )

    if bus is not None:
        redis_claimed = await claim_chat_turn_effect_redis(
            bus,
            effect=EFFECT_TTS,
            chat_correlation_id=correlation_id,
        )
        if redis_claimed is False:
            logger.info("voice.tts.skipped_already_done corr=%s sid=%s", correlation_id, session_id)
            return

    chunks: list[str] = []
    if getattr(settings, "HUB_TTS_STREAM_ENABLED", True):
        chunks = chunk_text_for_speech(
            text,
            first_chunk_chars=int(settings.HUB_TTS_STREAM_FIRST_CHUNK_CHARS),
            chunk_chars=int(settings.HUB_TTS_STREAM_CHUNK_CHARS),
        )
    # Empty/whitespace text yields no chunks; fall through to the single-shot
    # call so synthesize_tts_reply keeps ownership of that "nothing to say"
    # decision rather than this function growing a second copy of it.
    if len(chunks) <= 1:
        chunks = [text]

    total = len(chunks)
    part: Optional[Tuple[str, int]] = None    # what the car has now
    speech = _SPEECH_LOCKS.setdefault(queue, asyncio.Lock())
    if aside and may_say is not None and speech.locked():
        return    # the car would skip it too: Orion is speaking there
    try:
        async with speech:
            for index, chunk in enumerate(chunks):
                if may_say is not None and not may_say():
                    break
                result = await synthesize_tts_reply(
                    chunk,
                    tts_client,
                    timeout_sec=float(settings.HUB_TTS_TIMEOUT_SEC),
                    lane="ws",
                    correlation_id=correlation_id,
                    session_id=session_id,
                    chunk_index=index,
                    chunk_total=total,
                )
                # The next part is made already, so there is no gap when the car is done with this one.
                if part is not None and not await _car_is_done_with(part, may_say):
                    break
                if not result:
                    return
                if aside and "tts_error" in result:
                    return    # it is on the page; a voice that failed on a small line is not worth a warning there
                msg = {**result, "state": "speaking" if "audio_response" in result else "idle"}
                if aside:
                    msg["aside"] = aside
                if may_say is not None:
                    msg["may_say"] = may_say    # drain_queue takes it out again
                    if getattr(may_say, "private", False):
                        msg["ends_if_cut"] = True
                # Chunk position rides the frame so a device report can say WHICH part
                # of the reply it covers (review round 3: one spoken reply is several
                # chunks, and per-chunk rows alone cannot answer "did she hear the
                # whole line"). The browser ignores unknown keys; talk_client echoes
                # both back in playback_done. An older client that does not echo them
                # leaves Hub writing per-chunk rows with no position -- same as before,
                # just without a line verdict.
                msg["chunk_index"] = index
                msg["chunk_total"] = total
                # How long each part is, so the page can work out whether the rest will
                # be ready in time (static/js/voice-cues.js) before it starts to speak.
                msg["chunk_chars"] = [len(c) for c in chunks]
                if "tts_error" in result:
                    # Stop the stream rather than skipping ahead. Playing chunk 3
                    # after chunk 2 failed would speak a reply with a hole in the
                    # middle and no indication anything was dropped -- worse than
                    # stopping, because it is silently wrong rather than visibly
                    # short. The browser surfaces tts_error as a warning line.
                    if index == 0:
                        if bus is not None:
                            await release_chat_turn_effect(bus, effect=EFFECT_TTS, chat_correlation_id=correlation_id)
                    msg["text"] = chunk
                    await queue.put(msg)
                    return
                if may_say is not None:
                    _CAR_PARTS.pop(part, None)
                    part = (str(correlation_id), index)
                    _CAR_PARTS[part] = asyncio.get_running_loop().create_future()
                await queue.put(msg)
            else:
                if part is None or await _car_is_done_with(part, may_say):
                    return
            if hasattr(may_say, "stop"):
                may_say.stop()
            if part is not None:
                await queue.put({"kind": "tts_drop", "correlation_id": correlation_id})
    except Exception:
        if bus is not None:
            await release_chat_turn_effect(bus, effect=EFFECT_TTS, chat_correlation_id=correlation_id)
        raise
    finally:
        _CAR_PARTS.pop(part, None)


async def websocket_endpoint(websocket: WebSocket):
    """Orion capability: Hub chat entry.

    Accepts every Hub chat WebSocket and routes each message by client mode;
    an Orion-mode or Agent-mode message with ORION_UNIFIED_TURN_ENABLED
    routes into run_unified_turn (real Claude via the FCC/harness-governor
    subprocess spawn) rather than the older direct Cortex request path.
    Agent mode joined this branch 2026-09-02 -- it used to call
    orion-context-exec directly (a service with zero live containers on
    athena, always failing), now it's the same FCC mechanism Orion mode
    already used, just tagged "agent" instead of "orion" for tracing. This
    function owns connection lifecycle and frame relay only — turn cognition
    lives in the unified turn orchestrator.

    Runtime evidence: connection_ready frame, relayed harness step frames, and
    the turn frames returned by the orchestrator. Start here when an
    Orion-mode message produced no turn frames at all.
    """
    import scripts.main
    bus = scripts.main.bus
    cortex_client = scripts.main.cortex_client
    tts_client = scripts.main.tts_client
    biometrics_cache = scripts.main.biometrics_cache
    notification_cache = scripts.main.notification_cache
    harness_step_relay = scripts.main.harness_step_relay
    rpc_bus = scripts.main.rpc_bus
    presence_state = scripts.main.presence_state
    presence_context_store = getattr(scripts.main, "presence_context_store", None)

    await websocket.accept()
    logger.info("WebSocket accepted.")
    if presence_state:
        presence_state.connected()

    connection_id = str(uuid.uuid4())
    # turn_closed_frames: the page is served from the checkout, so after a pull it can be newer than this
    # process. It ends a turn on turn_closed only when Hub says here that it sends one.
    await websocket.send_json(
        {"type": "connection_ready", "connection_id": connection_id, "turn_closed_frames": True,
         "longest_turn_sec": longest_live_turn_sec(),
         # "session_hello" is answered with "turns_resumed" (_resume_messages).
         "turns_resumed_frames": True,
         # The page shows its "Bring someone's words" button only when this process and the governor can keep them apart.
         "carried_words": await carried_words.can_bring(settings),
         # The places a message may say it came from. A page newer than this Hub names only these: an unknown one fails
         # the turn's situation brief.
         "surfaces": list(get_args(SurfaceContextV1.model_fields["surface"].annotation))}
    )

    # No sandbox git sync here any more (issue #4358): Orion can write the sandbox's .git/config, so
    # git in the Hub would run Orion's config next to the Hub's socket. The governor syncs it.

    client_meta = {
        "user_agent": websocket.headers.get("user-agent"),
        "origin": websocket.headers.get("origin"),
        "x_forwarded_for": websocket.headers.get("x-forwarded-for"),
        "client_host": getattr(websocket.client, "host", None),
        "client_port": getattr(websocket.client, "port", None),
    }

    # Soft warning if services missing, but keep connection alive
    if not bus or not cortex_client:
        logger.warning("OrionBus/CortexClient not ready. Chat will be limited.")
        await websocket.send_json(await _with_biometrics({
            "llm_response": "[SYSTEM WARNING] Bus disconnected. Brain is offline, but UI is active.", 
            "state": "idle"
        }, cache=biometrics_cache))

    history: List[Dict[str, Any]] = [
        {"role": "system", "content": mini_personality_summary()}
    ]

    tts_q: asyncio.Queue = asyncio.Queue()
    # Explore-talk (spec 2026-12-11, issues #5034/#5035): the three outbound
    # registries -- notifications, endogenous outreach, room relay -- are NOT
    # registered at accept any more. A car socket must never be in them (mail,
    # notifications, and room replies would play on the car speaker, including
    # after the session ended), and Hub cannot know which kind of socket this
    # is until its first frame. Browser tabs send their `session_hello`
    # handshake immediately on connect, so _register_outbound_registries below
    # runs within milliseconds of accept for every browser tab -- the
    # open-but-idle-tab outreach case the old accept-time comment cared about
    # is unchanged in practice. A car socket never calls it at all.
    drain_task = asyncio.create_task(drain_queue(websocket, tts_q, biometrics_cache, connection_id=connection_id))

    # Endogenous outreach needs two things by reference: this socket's outbound
    # queue (to push an unsolicited Orion bubble) and its running turns (so it
    # never speaks over a turn in flight). Best-effort: outreach is optional.
    endogenous_outreach = getattr(scripts.main, "endogenous_outreach", None)
    # Same queue, so a Claude reply reaches the browser by the identical path
    # an Orion outreach bubble does.
    room_relay = getattr(scripts.main, "room_claude_relay", None)

    # One join per socket. The hello path and the message-path backstop both
    # call _register_outbound_registries; re-registering would reset the
    # session_id outreach and the room relay already learned.
    _outbound_registered = False

    def _register_outbound_registries() -> None:
        """Join the notification / outreach / room-relay fan-out. Called on
        the browser's session_hello handshake AND, as a backstop, on the first
        ordinary message from a non-car socket -- NOT at accept: a verified car
        socket must stay out of all three (explore-talk spec; otherwise mail,
        notifications, and room replies play on the car speaker even after the
        session ended). note_busy/note_idle/note_session on an unregistered
        connection are no-ops, so the loop below is safe before this runs.

        The backstop matters because app.js only sends the connect-time hello
        when it already has a stored session id (static/js/app.js:11809
        `if (orionSessionId)`): a first-ever tab, a cleared-storage or private
        window has none, so it never sends that hello. Without this it would
        sit outside the fan-out for the whole life of the socket -- no outreach
        bubble, no notifications, no room replies -- which is exactly the
        unsolicited-mail path this move was supposed to leave intact.
        Idempotent: outreach and room relay key their registry by connection_id
        and re-registering would reset a session_id already learned."""
        nonlocal _outbound_registered
        if _outbound_registered:
            return
        _outbound_registered = True
        if notification_cache is not None:
            notification_cache.register_queue(tts_q)
        if endogenous_outreach is not None:
            endogenous_outreach.register_connection(connection_id, tts_q, lanes.any_turn)
        if room_relay is not None:
            room_relay.register_connection(connection_id, tts_q)

    async def _resume_messages(hello: Dict[str, Any]) -> None:
        """Give this page the durable messages it should have again. It hears which ones before any frame of theirs, also
        when there are none: a turn it still waits for and that is not in the list is lost."""
        session_id = str(hello.get("session_id") or "").strip()
        briefs = await durable_chat_delivery.messages_to_resume(
            _durable_chat_stores()["pool"], session_id=session_id, open_turns=hello.get("open_turns")) if session_id else []
        await _safe_ws_send_json(websocket, {
            "kind": "turns_resumed",
            "turns": [{"correlation_id": b.chat_correlation_id, "message": b.message, "sent_at": b.sent_at.isoformat(),
                       "mode": b.mode, "attachments": [a.model_dump(mode="json") for a in b.attachments],
                       "carried": (b.client_meta or {}).get(CARRIED_KEY)} for b in briefs],
            # They had no run of their own yet, so they are not in "turns". They are not lost either: sent again, each would
            # be answered twice.
            "maybe_read": [item for other, there in list(_ACTIVE_TURNS_BY_CONNECTION.items())
                           if session_id and other != connection_id for item in there.maybe_read(session_id)]})
        for brief in briefs:
            if not lanes.holds(brief.chat_correlation_id):
                lanes.submit(
                    lane_for_label(brief.fcc_model_label, unified_enabled=bool(settings.ORION_UNIFIED_TURN_ENABLED),
                                   parallel_enabled=bool(getattr(settings, "HUB_PARALLEL_LANE_TURNS_ENABLED", True))),
                    {"session_id": session_id, "mode": brief.mode}, resume=brief)

    async def _rejoin_turn(lane: Lane, message: LaneMessage) -> None:
        """A resumed message's place on its lane. Its run was made before, so nothing about her message is recorded again:
        no mood capture, no reply stamp, no claim."""
        brief = message.resume
        chat_id, turns = brief.chat_correlation_id, int(getattr(settings, "HUB_CONTEXT_TURNS", 10))
        lane.active_turn.update(correlation_id=chat_id, kind=brief.mode)
        her_item = _restored_line(history, brief)
        restored = her_item is not None
        if her_item is None:
            her_item = {"role": "user", "content": brief.message, "ts": brief.sent_at.isoformat(), "turn_id": chat_id,
                        STILL_ANSWERING_KEY: True, CARRIED_KEY: (brief.client_meta or {}).get(CARRIED_KEY)}
            history.append(her_item)
            message.history_item = her_item
        page = TurnSocket(websocket, correlation_id=chat_id)
        try:
            with _muttering(chat_id, brief.message, spoken=False, session_id=brief.session_id):
                frames = await durable_chat_delivery.rejoin(
                    brief, bus=bus, page=_BrowserPage(page, biometrics_cache), **_durable_chat_stores())
        finally:
            lane.active_turn.update(correlation_id=None, kind=None)
            message.can_stop = False
        await page.send_json(await _with_biometrics({"state": "idle"}, cache=biometrics_cache))
        reply_text = extract_unified_turn_final_text(frames)
        if reply_text:
            message.stopped = False
            later = interjections.answered_with(frames, [*lane.waiting, *lane.gone], chat_id=chat_id)
            if later and not restored:
                her_item["content"] = "\n\n".join([her_item["content"], *later])
            if page.open and not nothing_to_add(frames):
                dispatch_tts_reply(text=reply_text, disable_tts=brief.disable_tts, tts_client=tts_client, tts_q=tts_q,
                                   correlation_id=chat_id, session_id=brief.session_id, lane=brief.mode, bus=bus)
        message.declined, message.deferred = declined(frames), deferred(frames)
        if restored:
            message.answered = bool(reply_text)
        else:
            message.answered = append_live_assistant_reply(history, reply_text, answering=her_item)
            trim_history_window(history, turns)

    def _is_orion_chat(data: Dict[str, Any]) -> bool:
        """A message of hers that Orion's full turn answers. Not the game page (it can be a guest) and not a rest note."""
        surface = data.get("surface_context")
        return bool(
            settings.ORION_UNIFIED_TURN_ENABLED and settings.ORION_HARNESS_GOVERNOR_ENABLED
            and str(data.get("mode") or "").strip().lower() in ("orion", "agent")
            and not (isinstance(surface, dict) and surface.get("surface") == "retro") and not rest_note_meta(data))

    def _keeps_lines(message: LaneMessage) -> bool:
        """Whether its autopilot lines are stored. Not for a message somebody other than Juniper sent: they would come back in hers."""
        return not (bool(message.data.get("no_write", settings.HUB_DEFAULT_NO_WRITE)) or (message.door and message.door.not_kept())
                    or _fenced_for(message) is not None)

    def _note_end(message: LaneMessage) -> None:
        """A message is over, and what was said to it on autopilot says how (scripts/autopilot_lines.py). The saved reply closed the
        lines of one that was answered. What it did not close, it did not know of: a line that came late, or an answer that no turn
        wrote (a claimed pull request)."""
        message_id, how = message.correlation_id or message.turn_id, message.ended_without_reply
        if not message_id or not _keeps_lines(message) or not _is_orion_chat(message.data):
            return
        if how:
            autopilot_lines.ended(message_id, how)
        else:
            autopilot_lines.answered([message_id], answered_in=message.answered_in or message_id, session_id=message.data.get("session_id"))

    def _start_beside(message: LaneMessage, words: str, *, spoken: bool) -> None:
        """What runs beside the lane from the moment her words are known: the quick ack, and the offer to a running turn."""
        if not words.strip() or not _is_orion_chat(message.data):
            return
        if settings.HUB_QUICK_ACK_ENABLED:
            message.ack = _keep_task(asyncio.create_task(_quick_ack(message, words, spoken=spoken)))
        # At the car a second clip waits for its own turn: only that turn hears whether somebody else says a name in it.
        if settings.HUB_INTERJECT_ENABLED and message.door is None and not message.data.get("attachments") and message.data.get("carried") is None \
                and match_pr_review_claim(words) is None:    # a joined message is words alone: what it carries would be lost
            async def outreach() -> Optional[str]:
                await _settle_game_player(message)    # asked once, before the message is offered to a running turn
                if not bus or bool(message.data.get("no_write", settings.HUB_DEFAULT_NO_WRITE)):
                    return None    # its turn would get no stamp either
                return (await reply_stamp_for_session(message.data.get("session_id"))).get("in_reply_to")

            _keep_task(asyncio.create_task(interjections.offer(
                message, words, joins=_joins, outreach=outreach, bus=rpc_bus or bus, settings=settings,
                lane_of=lambda m: next((ln for ln in lanes.lanes.values() if m is ln.current or m in ln.waiting), None))))

    def _joins(running: LaneMessage, waiting: LaneMessage) -> bool:
        def kind(m: LaneMessage) -> tuple:
            return (str(m.data.get("session_id") or ""), str(m.data.get("mode") or "").strip().lower(),
                    bool(m.data.get("no_write", settings.HUB_DEFAULT_NO_WRITE)), m.origin, m.listener)
        return not running.stopped and not running.answered and _is_orion_chat(running.data) and kind(running) == kind(waiting)

    def _say_aside(line: str, aside: str, *, session_id: Any, may_say: Optional[Callable[[], bool]] = None) -> None:
        if tts_client is not None:
            _keep_task(asyncio.create_task(run_tts_remote(
                line, tts_client, tts_q, correlation_id=quick_ack.speech_id(), session_id=str(session_id or "-"), aside=aside, may_say=may_say)))

    def _fenced_for(message: LaneMessage) -> Optional[ListenerV1]:
        return turn_listener(message.door.listener if message.door else message.listener, utterance_origin=message.origin,
                             fence_on=settings.HUB_LISTENER_FENCE_ENABLED is True)

    async def _settle_game_player(message: LaneMessage) -> None:
        """Who sent a message from the game page, by what the page was told. A stated guest is fenced. When nobody was stated, the
        page cannot tell, and Juniper's own game must lose nothing: such a turn keeps what it had before the fence."""
        if settings.HUB_LISTENER_FENCE_ENABLED is not True or message.listener is not None or not _from_the_game_page(message.data) \
                or is_third_party_room(message.data):
            return
        from scripts.retro_commentary import who_plays

        _player, sitting = await who_plays(bus)
        stated = (sitting or {}).get("player_stated")
        message.listener = juniper_alone() if stated in (None, "", "juniper") else ListenerV1(kind="unknown")
        message.origin = "juniper" if stated == "juniper" else None

    async def _quick_ack(message: LaneMessage, words: str, *, spoken: bool) -> None:
        """One line on autopilot, beside the turn and never in front of it (orion/hub/quick_ack.py). Never raises."""
        chat_id, data, door = str(message.turn_id), message.data, message.door
        if door is not None:
            not_kept.from_here_on(door.not_kept)
        try:
            await _settle_game_player(message)
            # At the car it speaks before anybody has read whether a name was said. So it is always written as for somebody unknown.
            line, why = await quick_ack.ack_line(
                user_message=words, before="" if door else quick_ack.before_lines([m for m in history if m.get("turn_id") != chat_id]),
                doing="" if door else get_runtime_activity().doing_now(), message_id=chat_id, bus=rpc_bus or bus, settings=settings,
                listener=ListenerV1(kind="unknown") if door else _fenced_for(message), keep_nothing=bool(door and door.not_kept()))
            if line:
                await quick_ack.keep_ack(bus, chat_id, line, not_kept=bool(door and door.not_kept()))    # before the check: the turn can end while Redis is asked
                if message.closed or message.stopped or message.answered:
                    line, why = None, "turn_over"
            if _keeps_lines(message):
                autopilot_lines.ack(chat_id, session_id=data.get("session_id"), line=line, miss_reason=why)
                if message.closed:
                    _note_end(message)    # its end was noted before there was a row
            if not line:
                return
            message.ack_line = line
            await TurnSocket(websocket, correlation_id=chat_id).send_json(
                {"kind": "quick_ack", "correlation_id": chat_id, "client_turn_id": message.client_turn_id, "text": line})
            if spoken and not data.get("disable_tts", False):
                message.replied = True    # no chime after it
                _say_aside(line, "ack", session_id=data.get("session_id"),
                           may_say=door.voice(to_anybody=True) if door else None)
        except Exception:  # noqa: BLE001
            logger.warning("quick_ack_failed corr=%s", chat_id, exc_info=True)

    async def _mutter(chat_id: str, words: str, *, spoken: bool, session_id: Any, save: bool, door: Any = None) -> None:
        """About once a minute, one line about the step Orion is on. Only when there are new steps. Ends with its turn. At the car it is
        for Juniper alone, so it waits until the stance has read the message, and ends when that says that somebody else speaks."""
        said: List[str] = []
        seen: Dict[str, int] = {}
        page = TurnSocket(websocket, correlation_id=chat_id)
        while True:
            await asyncio.sleep(float(settings.HUB_QUICK_MUTTER_EVERY_SEC))
            if door is not None and (door.fenced or door.not_kept()):
                return
            if door is not None and not door.listened:
                continue
            try:
                attempt = durable_chat_delivery.running_attempt(chat_id) or chat_id
                count, steps = get_runtime_activity().work_of(attempt)
                if count <= seen.get(attempt, 0) or not page.open:
                    continue
                seen[attempt] = count
                line = await quick_ack.mutter_line(
                    user_message=words, steps=steps, said=said[-3:], message_id=chat_id, bus=rpc_bus or bus, settings=settings)
                if not line or line in said or (door is not None and (door.not_kept() or not door.may_say())):
                    continue
                said.append(line)
                if save:
                    autopilot_lines.mutter(chat_id, session_id=session_id, line=line)
                await page.send_json({"kind": "quick_mutter", "correlation_id": chat_id, "text": line})
                speech = _SPEECH_LOCKS.get(tts_q)
                if spoken and not (speech is not None and speech.locked()) and not (
                        explore_talk.is_car_socket(connection_id) and explore_talk.car_is_speaking()):
                    _say_aside(line, "mutter", session_id=session_id, may_say=door.voice() if door is not None else None)
            except Exception:  # noqa: BLE001 -- the turn goes on
                logger.warning("quick_mutter_failed corr=%s", chat_id, exc_info=True)

    @contextlib.contextmanager
    def _muttering(chat_id: str, words: str, *, spoken: bool, session_id: Any, save: bool = True, door: Any = None) -> Any:
        on = settings.HUB_QUICK_ACK_ENABLED and float(settings.HUB_QUICK_MUTTER_EVERY_SEC) > 0
        task = asyncio.create_task(_mutter(chat_id, words, spoken=spoken, session_id=session_id, save=save, door=door)) if on else None
        try:
            yield
        finally:
            if task is not None:
                task.cancel()

    one_clip_at_a_time = asyncio.Lock()    # first come, first served

    async def _hear(message: LaneMessage) -> Optional[str]:
        """Write out one voice message, show her the words, and start the continuer. Returns the words, or None when
        there are none; then she has been told. It runs beside the lanes, from the moment the message arrives: a
        message that waits behind a long turn is heard now, and answered when its lane is free. One clip at a time on a
        connection, in the order she spoke, and each clip's time limit starts when it is its turn."""
        data = message.data
        if message.door is not None:
            not_kept.from_here_on(message.door.not_kept)
        session_id = data.get("session_id")
        page = TurnSocket(websocket, correlation_id=message.client_turn_id or "unnamed")
        is_car = explore_talk.is_car_socket(connection_id)
        received_at = datetime.now(timezone.utc)
        ticket = continuers.spoken_message(connection_id)
        client_audio_meta = sanitize_client_audio_meta(data.get("client_audio_meta"))

        message.turn_id = str(uuid.uuid4())

        async def not_heard(error: str, reason: str, *, debug: bool = True, **meta: Any) -> None:
            if message.closed:
                return
            frame: Dict[str, Any] = {"error": error, "state": "idle"}
            audio_debug = build_audio_debug(client_audio_meta=client_audio_meta, **meta) if debug else None
            if audio_debug:
                frame["audio_debug"] = audio_debug
            await page.send_json(await _with_biometrics(frame, cache=biometrics_cache))
            if settings.HUB_CONTINUER_ENABLED and not data.get("no_write", settings.HUB_DEFAULT_NO_WRITE):
                continuers.not_heard(
                    surface=spoken_surface(data, is_car=is_car), correlation_id=message.turn_id, session_id=session_id,
                    speech_ended=speech_end_of(data, received_at), reason=reason)

        try:
            audio_byte_len = len(base64.b64decode(data.get("audio") or "", validate=False))
        except Exception:
            audio_byte_len = 0
        if is_car and client_audio_meta and client_audio_meta.get("capture_device"):
            # Review round 3 (Q4): which card captured this clip must outlive whoever ran app.cli talk -- one
            # durable row per car clip, next to the playback rows that name speakers.
            explore_talk.note_capture_device(connection_id, device=str(client_audio_meta["capture_device"]))
        logger.info(
            "voice.ws.audio_received session_id=%s audio_bytes=%d client_meta=%s",
            session_id, audio_byte_len, client_audio_meta,
        )
        if not tts_client:
            return await not_heard("STT service unavailable", "stt_unavailable", debug=False)
        async with one_clip_at_a_time:
            if message.closed:
                return None    # taken back, or its page went, before its turn came
            return await _write_out(message, page=page, ticket=ticket, is_car=is_car, received_at=received_at,
                                    client_audio_meta=client_audio_meta, audio_byte_len=audio_byte_len, not_heard=not_heard)

    async def _write_out(message: LaneMessage, *, page: TurnSocket, ticket: int, is_car: bool, received_at: datetime,
                         client_audio_meta: Any, audio_byte_len: int, not_heard: Callable[..., Any]) -> Optional[str]:
        data = message.data
        session_id = data.get("session_id")
        audio_format = data.get("audio_format") or data.get("format") or "wav"
        logger.info("voice.stt.start session_id=%s format=%s", session_id, audio_format)
        try:
            stt_result = await asyncio.wait_for(
                tts_client.transcribe(STTRequestPayload(
                    audio_b64=data.get("audio"),
                    language=data.get("language") or "en",
                    format=audio_format,
                    options={"client_audio_meta": client_audio_meta} if client_audio_meta else None,
                )),
                timeout=float(settings.HUB_STT_TIMEOUT_SEC),
            )
            transcript = (stt_result.text or "").strip()
            logger.info("voice.stt.done session_id=%s transcript_len=%d", session_id, len(transcript))
            if not transcript:
                meta = stt_result.metadata or {}
                logger.info("voice.stt.empty session_id=%s meta=%s client_meta=%s", session_id, meta, client_audio_meta)
                return await not_heard(
                    empty_transcript_error_message(
                        client_audio_meta=client_audio_meta, stt_meta=meta, audio_byte_len=audio_byte_len),
                    "no_words", stt_meta=meta,
                )
        except asyncio.TimeoutError:
            logger.error(
                "voice.stt.error session_id=%s err=STT timed out after %ss", session_id, settings.HUB_STT_TIMEOUT_SEC)
            return await not_heard("Transcription timed out", "stt_timeout")
        except Exception as e:  # noqa: BLE001
            logger.error("voice.stt.error session_id=%s err=%s", session_id, e)
            return await not_heard(
                str(e).strip().removeprefix("STT error:").strip() or "Transcription failed", "stt_failed")

        heard_at = datetime.now(timezone.utc)
        if message.closed:
            return transcript  # taken back while it was being written out: nothing to show or to answer
        message.words = transcript
        await page.send_json(await _with_biometrics(
            {"transcript": transcript, "is_text_input": False, "client_turn_id": message.client_turn_id},
            cache=biometrics_cache,
        ))
        _start_beside(message, transcript, spoken=True)
        if settings.HUB_CONTINUER_ENABLED:
            _keep_task(asyncio.create_task(_acknowledge(
                message, page=page, ticket=ticket, is_car=is_car, received_at=received_at, heard_at=heard_at)))
        return transcript

    async def _acknowledge(message: LaneMessage, *, page: TurnSocket, ticket: int, is_car: bool, received_at: datetime,
                           heard_at: datetime) -> None:
        """The continuer (scripts/continuer.py): beside the turn, never in front of it."""
        data = message.data
        frame = await continuers.acknowledge(
            connection_id=connection_id, ticket=ticket, send=page.send_json,
            surface=spoken_surface(data, is_car=is_car), correlation_id=str(message.turn_id),
            client_turn_id=message.client_turn_id, session_id=data.get("session_id"),
            speech_ended=speech_end_of(data, received_at), heard_at=heard_at,
            voice_on=not data.get("disable_tts", False), speaker_busy=is_car and explore_talk.car_is_speaking(),
            over=lambda: message.closed or message.stopped or message.replied,
            play_within_sec=float(settings.HUB_CONTINUER_PLAY_WITHIN_SEC),
            save=not (bool(data.get("no_write", settings.HUB_DEFAULT_NO_WRITE)) or (message.door and message.door.not_kept())),
        )
        if not is_car or frame is None:
            return
        # The car has no screen. The open page of the same thread shows the mark, without the sound.
        mark = {k: frame[k] for k in ("kind", "continuer_id", "turn_correlation_id", "surface")}
        for other in explore_talk.browser_connections(explore_talk.live_browser_session() if message.door else data.get("session_id")):
            lanes_there = _ACTIVE_TURNS_BY_CONNECTION.get(other)
            if lanes_there is not None:
                await lanes_there.tell(mark)

    async def _run_lane(lane: Lane) -> None:
        """One compute lane's turns, in order. Different lanes run at the same time (scripts/turn_lanes.py).
        Every `continue` below ends this turn: the page is told and the lane takes its next message."""
        active_turn = lane.active_turn
        async for message in lanes.messages(lane):
            if message.resume is not None:
                await _rejoin_turn(lane, message)
                continue
            if message.answered_in:
                continue    # the turn before it read it and answered both: the page is told by turn_closed
            data = message.data
            not_kept.from_here_on(message.door.not_kept if message.door is not None else False)
            # Every frame of this turn goes through here: a page that left must not end the turn before its
            # transcript is answered or its reply is saved.
            page = TurnSocket(websocket, correlation_id=message.client_turn_id or "unnamed")
            mode = data.get("mode") or ("auto" if settings.HUB_AUTO_DEFAULT_ENABLED else "brain")
            client_mode = str(mode or "").strip().lower()
            disable_tts = data.get("disable_tts", False)
            diagnostic = bool(
                data.get("diagnostic")
                or (isinstance(data.get("options"), dict) and data.get("options", {}).get("diagnostic"))
            )
            session_id = data.get("session_id")
            publish_session_id = session_id or "unknown"
            if not explore_talk.is_car_socket(connection_id):
                # Browser tabs keep their thread current on every message;
                # car sockets resolve theirs at the claim gate instead. A
                # non-car socket that never sent session_hello (first-ever tab,
                # cleared storage -- app.js only sends the hello when it has a
                # stored session id) joins the fan-out here, once. A REFUSED
                # car claim stays barred from all three registries on this
                # socket too (issue #5035): mail would play on the speaker.
                if not explore_talk.car_claim_barred(connection_id):
                    _register_outbound_registries()
                explore_talk.note_browser_session(connection_id, session_id)
            if message.door is not None:
                message.door.refresh()    # the one before it in the lane may have said who they are
            if endogenous_outreach is not None and message.door is None:
                # session_id is client-side (localStorage) and only reaches Hub
                # here, so this is the one place outreach can learn which thread
                # to post into.
                endogenous_outreach.note_session(connection_id, session_id)
            _rr = getattr(scripts.main, "room_claude_relay", None)
            if _rr is not None and message.door is None:
                _rr.note_session(connection_id, session_id)
            if not session_id and diagnostic:
                logger.warning("Missing session_id; publishing chat history with session_id=unknown")
            no_write = bool(data.get("no_write", settings.HUB_DEFAULT_NO_WRITE)) or bool(message.door and message.door.no_write)

            # Trace Verb & Test Stub Logic ---
            # 1. Default to general chat
            trace_verb = "chat_general"

            # 2. Map modes to verbs for the Visualizer
            if mode == "agent":
                trace_verb = "task_execution"
            elif mode == "council":
                trace_verb = "council_deliberation"
            elif isinstance(data.get("verbs"), list) and len(data.get("verbs")) == 1:
                candidate_verb = str(data.get("verbs")[0] or "").strip()
                if candidate_verb:
                    trace_verb = candidate_verb

            # 3. Force verb for Test/Stub Submissions
            if data.get("test_mode") or data.get("submission_id"):
                trace_verb = "test_submission"
            # -----------------------------------------

            transcript: Optional[str] = None
            is_text_input = False

            # 1. Input Processing
            possible_text = data.get("text_input") or data.get("text") or data.get("content")
            if possible_text:
                transcript = possible_text
                is_text_input = True
            elif data.get("audio"):
                if tts_client:
                    await page.send_json(
                        await _with_biometrics({"state": "processing"}, cache=biometrics_cache)
                    )
                # Started when the message came in (_hear), so the wait here is what is left of it.
                if message.hearing is None:
                    message.hearing = _keep_task(asyncio.create_task(_hear(message)))
                transcript = await message.hearing
            if not transcript:
                continue
            try:
                carried = await carried_words.bring(data, transcript, settings=settings, to_orion=_is_orion_chat(data) and _fenced_for(message) is None)
            except ValueError as exc:
                await page.send_json(await _with_biometrics({"error": str(exc), "state": "idle"}, cache=biometrics_cache))
                continue

            # Game company patch 3 (scripts/retro_commentary.py): a person spoke. A running game line yields
            # first (its row is marked before it is killed; in the background, never in front of this turn). A
            # message from the game page (surface "retro") gets the game's frames, and a guest's gets its own
            # history source and no Juniper origin.
            retro_origin: Optional[str] = message.origin
            _retro_commentary = getattr(scripts.main, "retro_commentary", None)
            if _retro_commentary is not None:
                _retro_commentary.person_spoke()      # the yield starts now, before any other await
            _surface_ctx = data.get("surface_context") if isinstance(data.get("surface_context"), dict) else {}
            _retro_player: Optional[str] = None
            if _surface_ctx.get("surface") != "retro":
                # Only the game page's path sets these, server side; a client cannot borrow them.
                if data.get("source") in ("retro_commentary", "retro_guest") or data.get("chat_history_source") == "retro_guest":
                    data = {k: v for k, v in data.items() if k not in ("source", "chat_history_source")}
            if _surface_ctx.get("surface") == "retro":
                try:
                    from scripts.retro_commentary import prepare_retro_turn

                    data, retro_origin, transcript, _retro_player = await prepare_retro_turn(
                        data, transcript, bus=bus, commentary=_retro_commentary)
                except Exception:  # noqa: BLE001 -- unknown speaker: never recorded as Juniper
                    logger.warning("retro_chat_turn_prepare_failed session=%s", session_id, exc_info=True)
                    data = dict(data, chat_history_source="retro_guest")
                    data.pop("source", None)
                    retro_origin, _retro_player = None, "guest"
            await _settle_game_player(message)
            fenced = _fenced_for(message) is not None
            if _retro_commentary is not None and not (message.door and fenced):    # what it notes is that Juniper spoke
                _retro_commentary.note_human_message(surface=_surface_ctx.get("surface"), player=_retro_player,
                                                     text=data.get("text_input") or data.get("text") or transcript)

            # 2. Chat Execution
            if not cortex_client:
                await page.send_json(
                    await _with_biometrics(
                        {"error": "Cortex disconnected (Bus offline)", "state": "idle"},
                        cache=biometrics_cache,
                    )
                )
                continue

            if no_write:
                logger.info("NO_WRITE active (WS) sid=%s", session_id)
            if fenced and client_mode not in ("orion", "agent"):
                # The older way below loads Juniper's history and recall and knows no fence.
                client_mode, data = "orion", {**data, "mode": "orion"}
            if fenced and not settings.ORION_UNIFIED_TURN_ENABLED:
                await _safe_ws_send_json(websocket, {
                    "error": "Orion's full turn is off, and there is no other way to answer somebody who is not Juniper.", "state": "idle"})
                continue

            # ----------------------------
            # Hub-side short-term memory
            # ----------------------------
            # N = userassistant pairs; helper keeps up to 2*N messages.
            turns = int(data.get("context_turns") or getattr(settings, "HUB_CONTEXT_TURNS", 10))
            prompt_with_ctx = transcript
            # IMPORTANT: store the raw user message for next turn
            # "ts" = when Hub received it (UTC). Rendered as a local time in
            # the harness RECENT CONVERSATION block so Orion can tell order
            # and elapsed time apart (orion/harness/prefix.py).
            her_item: Dict[str, Any] = {
                "role": "user",
                "content": transcript,
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            # A voice message was given its id when it was heard (_hear): its continuer already carries it.
            trace_id = message.turn_id or str(uuid.uuid4())
            if message.door is not None:
                car_door.runs(message.door, trace_id)
            her_item["turn_id"] = trace_id    # as its saved row (merge_live_lines)
            elsewhere = []
            # What was said before, for this turn, and where its own lines go. A turn somebody else hears starts from nothing, and
            # leaves nothing in the page's list: her next turn would read it as hers.
            thread, thread_session = history, session_id
            if fenced or message.door is not None:
                thread = history[:1]
            if message.door is not None and not fenced:
                # Juniper alone at the car: she may hear what was said in her open thread. The car's lines do not go there.
                thread_session = explore_talk.live_browser_session()
                if thread_session:
                    elsewhere = await _thread_for_the_car(thread, session_id=thread_session, connection_id=connection_id, turns=turns)
                merge_live_lines(thread, message.door.lines_with_her_alone())
            elif explore_talk.is_car_socket(connection_id) and message.door is None:
                elsewhere = await _thread_for_the_car(history, session_id=session_id, connection_id=connection_id, turns=turns)
            # What this turn sees, frozen now. Another lane's reply can land on
            # `history` during the awaits below. It would then sit after her
            # message, and turn_orchestrator takes her message out of the
            # recent-conversation block only when it is the last item, so she
            # would read as having said it twice.
            history_now = [dict(item) for item in thread]
            merge_live_lines(history_now, elsewhere)
            history_now.append(dict(her_item))
            thread.append(her_item)
            her_item.update(carried)    # for the turns after this one: this turn gets the words from client_meta
            # The mark other lanes' turns see on her message until this turn is
            # over (turn_lanes._finish removes it, whatever way the turn ends).
            her_item[STILL_ANSWERING_KEY] = True
            message.history_item = None if fenced else her_item    # her other lanes' turns read it

            message.correlation_id = trace_id

            # Cross-chat blend (2026-12-13 design): her message is on the tab's
            # list now, so read her OTHER browser sessions and build a blended
            # COPY for this turn only. `history` itself is never touched -- it
            # is what trim/append mutate and what publish_chat_turn writes
            # under this session id. Behind HUB_HISTORY_ALL_CHATS_ENABLED, on
            # since 2026-12-13; a failed read leaves the tab's own lines. An open tab is exactly
            # the case this exists for, so it runs on every turn, not only an
            # empty-list restore.
            turn_history = await blend_history_with_other_chats(
                history_now,
                session_id=thread_session,
                max_turns=turns,
                max_age_hours=float(getattr(settings, "HUB_HISTORY_REHYDRATE_MAX_AGE_HOURS", 48.0)),
                enabled=bool(getattr(settings, "HUB_HISTORY_ALL_CHATS_ENABLED", False)) and not fenced,
                correlation_id=trace_id,
            )

            # "agent" rides the exact same FCC/harness-governor path as
            # "orion" -- same claude -p spawn mechanism, same
            # run_unified_turn plumbing, just tagged differently below for
            # tracing (active_turn["kind"], cancellation, TTS lane). This
            # replaced Hub's Agent Mode calling into orion-context-exec
            # directly, a service that had zero containers deployed on
            # athena -- confirmed live 2026-09-02, every Agent-mode turn
            # failed with "context-exec run unreachable". Juniper: "context
            # exec is failed prototype"; she asked for Agent mode to route
            # through FCC like Orion does. The old lane and orion-context-exec
            # itself were deleted outright 2026-10-10.
            #
            # Reply stamp (2026-09-22), computed ONCE here, before the lane
            # split, because both lanes below publish this turn's history
            # row and the unified lane `continue`s before the legacy lane's
            # `turn_client_meta` is ever built. If Orion's last message in
            # this session was unsolicited (endogenous or curiosity outreach)
            # within 12h and nothing solicited has been said since, this
            # inbound turn is Juniper's answer to it: `in_reply_to` = that
            # row's correlation id, so the curiosity run story can show her
            # reply next to the reach-out that prompted it. Text and voice
            # alike (both land here after STT). Best-effort with a hard
            # timeout inside the helper: a DB failure costs the stamp, never
            # the turn. Skipped when this turn will not be written anyway.
            reply_stamp: Dict[str, Any] = {}
            # A rest note (orion/rest_mode/notes.py) was sent by a button: it answers no outreach.
            if bus and not no_write and not fenced:
                reply_stamp = rest_note_meta(data) or await reply_stamp_for_session(session_id)
                reply_stamp = lanes.first_to_answer(message, reply_stamp)
            reply_stamp.update(carried)
            # Deterministic chat claim for a named PR: do not enter the unified FCC turn.
            # A stopped message claims nothing (the stop check below ends it), and once the claim is being
            # made there is nothing left to stop.
            if client_mode in ("orion", "agent") and not message.stopped and not fenced and not carried and retro_origin == "juniper" and not is_third_party_room(data):
                from scripts.pr_review_claim_chat import handle_pr_review_claim_chat

                could_stop, message.can_stop = message.can_stop, False
                claim_reply = await handle_pr_review_claim_chat(
                    transcript, correlation_id=trace_id, requested_by=f"chat:ws:{client_mode}")
                message.can_stop = could_stop
                if claim_reply is not None:
                    text = str(claim_reply.get("text") or "")
                    await _safe_ws_send_json(
                        websocket,
                        await _with_biometrics(
                            {
                                "llm_response": text,
                                "state": "idle",
                                "chat_route": claim_reply.get("chat_route"),
                                "pr_review_claim": {
                                    "ok": claim_reply.get("ok"),
                                    "outcome": claim_reply.get("outcome"),
                                    "pr_number": claim_reply.get("pr_number"),
                                },
                            },
                            cache=biometrics_cache,
                        ),
                    )
                    if text:
                        message.answered = append_live_assistant_reply(thread, text, answering=her_item)
                        if message.door is not None:
                            await message.door.replied(turn_id=trace_id, words=transcript, reply=text)
                    if explore_talk.is_car_socket(connection_id):    # no screen there
                        explore_talk.note_car_turn_dispatch(connection_id, dispatch_tts_reply(
                            text=text, disable_tts=disable_tts, tts_client=tts_client, tts_q=tts_q, correlation_id=trace_id,
                            session_id=session_id, lane="pr_claim",
                            may_say=message.door.voice(text) if message.door is not None else None), correlation_id=trace_id)
                        if message.door is None:
                            _tell_open_pages(history, her_item, session_id=session_id, turns=turns)
                    trim_history_window(thread, turns)
                    continue
            if client_mode in ("orion", "agent") and settings.ORION_UNIFIED_TURN_ENABLED:
                if not settings.ORION_HARNESS_GOVERNOR_ENABLED:
                    # Pop the user turn just appended above -- no assistant
                    # turn will ever answer it on this early-exit path, and
                    # leaving it in `history` means a client that retries on
                    # the same socket gets two consecutive {role: user}
                    # entries with nothing in between (review finding,
                    # 2026-08-22: caught on the sibling import-guard path
                    # below, applies here too -- same shape, same fix).
                    _drop_history_item(thread, her_item)
                    await _safe_ws_send_json(
                        websocket,
                        await _with_biometrics(
                            {
                                "type": "turn_error",
                                "phase": "config",
                                "error": "harness_governor_disabled",
                            },
                            cache=biometrics_cache,
                        ),
                    )
                    continue
                # Guarded, not a bare module-level import -- confirmed live,
                # 2026-08-23: an ImportError here (orion/situational/
                # context.py's `datetime.UTC`, valid on the dev venv's
                # Python 3.12 but not this container's actual 3.10 runtime)
                # propagated straight out of this whole handler with no
                # `turn_error` frame ever sent -- unlike the
                # harness_governor_disabled case just above, which does.
                # The browser just saw the socket die mid-turn with zero
                # explanation, reading as a silent hang rather than a
                # visible, debuggable error.
                #
                # ImportError specifically, not Exception -- narrower on
                # purpose (review finding, 2026-08-23): this guard exists to
                # turn ONE confirmed failure mode (a py3.10-incompatible
                # stdlib import) into a client-visible error instead of a
                # dead socket. Swallowing every exception class here would
                # also mask an unrelated, unexpected failure somewhere in
                # turn_orchestrator's transitive import graph behind the
                # same generic "phase: import" message, indistinguishable
                # from this bug and re-attempted on every single message on
                # a long-lived connection instead of failing loud once.
                try:
                    from orion.hub.turn_orchestrator import run_unified_turn
                except ImportError as exc:
                    logger.error(
                        "turn_import_failed correlation_id=%s error=%s",
                        trace_id,
                        exc,
                    )
                    _drop_history_item(thread, her_item)
                    await _safe_ws_send_json(
                        websocket,
                        await _with_biometrics(
                            {
                                "type": "turn_error",
                                "phase": "import",
                                "error": str(exc),
                            },
                            cache=biometrics_cache,
                        ),
                    )
                    continue

                if message.stopped:
                    # Stopped before it reached the governor. She took it back, so
                    # it leaves the conversation too.
                    _drop_history_item(thread, her_item)
                    await _safe_ws_send_json(websocket, {"state": "idle"})
                    continue
                active_turn["correlation_id"] = trace_id
                # Mid-turn Cockpit entry: expose correlation_id as soon as the
                # unified turn is committed (before hops/reply). Fail-open —
                # a missed frame must not abort the turn.
                await _safe_ws_send_json(
                    websocket,
                    await _with_biometrics(
                        {
                            "kind": "turn_started",
                            "correlation_id": trace_id,
                            "client_turn_id": message.client_turn_id,
                            "mode": client_mode,
                        },
                        cache=biometrics_cache,
                    ),
                )
                # "orion" or "agent" -- both are FCC-via-governor turns;
                # turn_cancel.py's cancel_in_flight_turn() sends every kind
                # to the harness governor's cancel.
                active_turn["kind"] = client_mode
                # Affect bracket, leg 1 of 2. Fired here rather than earlier
                # (right after voice.stt.done) on purpose: everything between
                # those two points can still bail out with `continue`
                # (harness_governor_disabled, the turn_orchestrator import
                # guard), and a "pre" capture with no turn behind it and no
                # "post" to pair with is worse than no capture at all -- it
                # is a webcam recording of Juniper attributed to a
                # conversation that never happened. By this line the turn is
                # actually about to run. Never awaited: see
                # scripts/chat_turn_affect.py for why (up to ~195s) and for
                # the honest consequence (this capture colours the NEXT
                # turn, not this one).
                # subtitle: the transcript Hub ALREADY has from the browser
                # microphone, passed on the PRE leg only. This reverses an
                # earlier deliberate choice to send "" (see the
                # /capture_and_assess route docstring in
                # orion-juniper-affective-state), and the reversal is the
                # point: that choice was correct only while the affect
                # capture recorded its own audio a few seconds later, which
                # it no longer does. Juniper's report, 2026-08-26 -- two
                # divorced audio recordings meant the affect read could only
                # be grounded by her repeating herself into a worse mic.
                #
                # POST gets no subtitle deliberately: she is not speaking
                # then, so there is no transcript belonging to that window,
                # and reusing this one would present her opening words as if
                # they were her reaction to Orion's reply.
                if retro_origin == "juniper" and not explore_talk.is_car_socket(connection_id):
                    # A guest's chat-box turn is not a read of Juniper. A car
                    # turn is hers, but she is AT THE CAR: the affect capture
                    # is her laptop webcam and mic, so firing it would record
                    # an empty room attributed to her car session.
                    chat_turn_affect.fire(
                        settings=settings,
                        trigger=chat_turn_affect.TRIGGER_PRE,
                        correlation_id=trace_id,
                        is_voice_turn=not is_text_input,
                        subtitle=transcript,
                    )
                orion_turn_frames: list[dict] = []
                turn_page = TurnSocket(websocket, correlation_id=trace_id)
                continuity = build_continuity_messages(
                    # turn_history: this tab's lines plus the blend
                    # copy (see blend_history_with_other_chats above).
                    history=turn_history,
                    latest_user_prompt=transcript,
                    turns=turns,
                    keep_timestamps=True,
                )
                # A socket opened from a Docker network (Orion's sandbox) is never her browser
                # (issue #4932: gates POST /api/body/move).
                outside_docker = not is_docker_network_caller(getattr(websocket.client, "host", None))
                durable_frames: Optional[List[Dict[str, Any]]] = None
                mutters = _muttering(trace_id, transcript, spoken=not is_text_input and not disable_tts, session_id=session_id,
                                     save=not no_write, door=message.door) \
                    if _is_orion_chat(data) and not fenced and not (message.door and no_write) else contextlib.nullcontext()
                mutters.__enter__()
                try:
                    brief = None
                    if not fenced and _durable_chat_applies(data=data, bus=bus, speaker=retro_origin, connection_id=connection_id,
                                             no_write=no_write, session_id=session_id):
                        brief = durable_chat_delivery.brief_for(
                            data, chat_id=trace_id, session_id=session_id, text=transcript, mode=client_mode,
                            reply_stamp=reply_stamp, sent_at=message.received_at, outside_docker=outside_docker,
                            attempt_sec=float(settings.HUB_HARNESS_GOVERNOR_RPC_MAX_WAIT_SEC))
                    # Stopped while "turn_started" was being sent: no run is made. From here to the message's
                    # entry in durable_chat_delivery nothing is awaited, so a later Stop finds that entry.
                    if brief is not None and not message.stopped:
                        durable_frames = await durable_chat_delivery.answer_durably(
                            brief, bus=bus, page=_BrowserPage(turn_page, biometrics_cache), reply_stamp=reply_stamp, continuity=continuity,
                            presence=data.get("presence_context"),
                            source=_hub_source(), **_durable_chat_stores())
                    if durable_frames is not None or message.stopped:
                        orion_turn_frames = durable_frames or []
                        await turn_page.send_json(await _with_biometrics({"state": "idle"}, cache=biometrics_cache))
                    else:
                        orion_turn_frames = await run_unified_turn(
                            turn_page,
                            bus=bus,
                            correlation_id=trace_id,
                            session_id=session_id,
                            user_message=transcript,
                            payload=data,
                            continuity_messages=continuity,
                            with_biometrics=_with_biometrics,
                            biometrics_cache=biometrics_cache,
                            harness_rpc_bus=rpc_bus or bus,
                            harness_step_relay=harness_step_relay,
                            # The dict itself, also when empty: another lane's turn that ends without a
                            # reply can hand its stamp to this one while it runs (turn_lanes).
                            client_meta=reply_stamp,
                            # A guest on the game page is never Juniper (scripts/retro_commentary.py).
                            utterance_origin="juniper" if retro_origin == "juniper" and message.origin == "juniper"
                            and not (message.door and fenced) else None,
                            caller_outside_docker=outside_docker,
                            # Issue #5034: car_voice / typed stamped at the car
                            # claim gate; None for every browser turn.
                            turn_origin=str(data.get("turn_origin") or "").strip() or None,
                            user_sent_at=message.received_at,
                            listener=message.listener,
                            at_the_door=message.door,
                        )
                finally:
                    mutters.__exit__(None, None, None)
                    active_turn["correlation_id"] = None
                    active_turn["kind"] = None
                    message.can_stop = False
                    # Affect bracket, leg 2 of 2 -- in `finally`, not after
                    # it, so a turn that ERRORS still gets its closing read.
                    # An exchange that went wrong is exactly the one whose
                    # after-state is worth having, and a pre with no post is
                    # an unusable half of a matched pair.
                    #
                    # But NOT when the client is gone. The turn runs on after
                    # she closes the tab, so without this check its end would
                    # start a live webcam+mic recording of Juniper AFTER she
                    # left, attributed to a conversation she had already
                    # walked away from. That is the same objection the pre
                    # leg's own comment above makes (review finding,
                    # 2026-08-26). A disconnect is the one case
                    # where the missing half of the pair is the correct
                    # outcome.
                    if (websocket.client_state == WebSocketState.CONNECTED and retro_origin == "juniper"
                            and not explore_talk.is_car_socket(connection_id)):
                        # Car turn: no laptop webcam recording of an empty room.
                        chat_turn_affect.fire(
                            settings=settings,
                            trigger=chat_turn_affect.TRIGGER_POST,
                            correlation_id=trace_id,
                            is_voice_turn=not is_text_input,
                        )
                    else:
                        logger.info(
                            "chat_turn_affect_post_skipped corr=%s reason=client_disconnected",
                            trace_id,
                        )

                # Voice reply, orion lane. Confirmed live 2026-08-26 (real
                # incident, corr=7dc1bab2-97a4-4390-89a2-cdd1fa4f0092): this
                # lane's own `continue` above exits before EVER reaching the
                # classic lane's own "4. TTS" block further down in this
                # function -- so an Orion-mode turn had no path to speech at
                # all, structurally, regardless of disable_tts. Voice INPUT
                # (STT, above) always worked; voice OUTPUT never did for
                # this lane specifically. Mirrors the classic lane's own
                # will_tts gate (disable_tts, tts_client) so the two lanes
                # behave identically from the browser's point of view --
                # same `tts_q` the classic lane's own drain_task (defined
                # once per connection, above the while loop) already relays
                # audio through, so no new plumbing is needed on the
                # playback side, only the trigger.
                #
                # Deliberately scoped to the "final" frame's real
                # llm_response only -- NOT a turn_error frame's
                # partial_draft. A partial draft is real assistant-authored
                # text and the browser does render it as an Orion bubble,
                # but speaking it aloud on an error path is a materially
                # different, untested product decision left for a
                # deliberate follow-up rather than folded in silently here.
                #
                # Skipped on disconnect for the same reason the post-affect
                # leg is: synthesizing speech for a socket that is already
                # gone is pure waste, and the client_state check is already
                # right here.
                if _retro_commentary is not None and _surface_ctx.get("surface") == "retro":
                    # The game page's chat: the reply joins the sitting's recent chat (a line turn shows it).
                    _retro_commentary.note_reply_frames(orion_turn_frames)
                if websocket.client_state == WebSocketState.CONNECTED:
                    orion_final_text = extract_unified_turn_final_text(orion_turn_frames)
                    _orion_will_tts = dispatch_tts_reply(
                        text=orion_final_text,
                        extra_gate=not nothing_to_add(orion_turn_frames),
                        disable_tts=disable_tts,
                        tts_client=tts_client,
                        tts_q=tts_q,
                        correlation_id=trace_id,
                        session_id=session_id,
                        lane=client_mode,
                        # A durable message can be delivered again after a restart: it is spoken once.
                        bus=bus if durable_frames is not None else None,
                        may_say=message.door.voice(orion_final_text or "") if message.door is not None else None,
                    )
                    explore_talk.note_car_turn_dispatch(connection_id, _orion_will_tts, correlation_id=trace_id)
                reply_text = extract_unified_turn_final_text(orion_turn_frames)
                if reply_text:  # A Stop that came too late: the whole reply is on her page.
                    message.stopped = False
                    later = interjections.answered_with(orion_turn_frames, [*lane.waiting, *lane.gone], chat_id=trace_id)
                    if later:    # as its saved row
                        her_item["content"] = "\n\n".join([her_item["content"], *later])
                message.declined, message.deferred = declined(orion_turn_frames), deferred(orion_turn_frames)
                # Orion's reply joins history (see append_live_assistant_reply).
                message.answered = append_live_assistant_reply(thread, reply_text, answering=her_item)
                trim_history_window(thread, turns)
                if message.door is not None:
                    if reply_text:
                        await message.door.replied(turn_id=trace_id, words=str(her_item["content"]), reply=reply_text)
                elif explore_talk.is_car_socket(connection_id) and not fenced:
                    _tell_open_pages(history, her_item, session_id=session_id, turns=turns)
                continue

            # Build outbound chat request through shared builder to keep WS/HTTP identical
            inactive = validate_single_verb_override(data, node_name=settings.NODE_NAME, prompt=transcript)
            if inactive:
                await page.send_json(await _with_biometrics({"error": inactive.get("message") or inactive.get("error")}, cache=biometrics_cache))
                continue

            continuity_messages = build_continuity_messages(
                history=turn_history,
                latest_user_prompt=transcript,
                turns=turns,
            )
            data = dict(data)
            data = await _apply_hub_direct_social_room_mode(data)
            data = inject_session_presence(data, str(session_id or "anonymous"), presence_context_store)
            data["mutation_cognition_context"] = build_mutation_cognition_context()
            try:
                chat_req, route_debug, use_recall = build_chat_request(
                    payload=data,
                    session_id=session_id,
                    user_id=data.get("user_id"),
                    trace_id=trace_id,
                    default_mode="brain",
                    auto_default_enabled=bool(settings.HUB_AUTO_DEFAULT_ENABLED),
                    source_label="hub_ws",
                    prompt=prompt_with_ctx,
                    messages=continuity_messages,
                    utterance_origin="juniper" if retro_origin == "juniper" else None,
                )
            except HubRequestValidationError as exc:
                await page.send_json(
                    await _with_biometrics(
                        {"error": str(exc), "error_code": exc.code},
                        cache=biometrics_cache,
                    )
                )
                continue
            workflow_request = chat_req.metadata.get("workflow_request") if isinstance(chat_req.metadata, dict) else None
            execution_policy = workflow_request.get("execution_policy") if isinstance(workflow_request, dict) else None
            logger.info(
                "workflow_resolution_result %s",
                json.dumps(
                    {
                        "correlation_id": trace_id,
                        "matched_workflow_id": (workflow_request or {}).get("workflow_id") if isinstance(workflow_request, dict) else None,
                        "fallback_route": route_debug.get("fallback_route"),
                        "reason": route_debug.get("workflow_resolution_reason"),
                    },
                    sort_keys=True,
                    default=str,
                ),
            )
            logger.info(
                "hub_workflow_request corr=%s sid=%s workflow_id=%s invocation_mode=%s schedule_kind=%s source=ws",
                trace_id,
                session_id,
                (workflow_request or {}).get("workflow_id") if isinstance(workflow_request, dict) else None,
                (execution_policy or {}).get("invocation_mode") if isinstance(execution_policy, dict) else None,
                ((execution_policy or {}).get("schedule") or {}).get("kind") if isinstance(execution_policy, dict) else None,
            )
            if route_debug.get("verb"):
                trace_verb = str(route_debug["verb"])
            chat_req.metadata = dict(chat_req.metadata or {})
            chat_req.metadata["trace_verb"] = trace_verb
            mode = chat_req.mode
            recall_payload = chat_req.recall or {"enabled": use_recall}
            turn_client_meta = dict(client_meta)
            # Same reply stamp as the unified lane above (computed once,
            # before the split); every later publish on this lane copies from
            # `turn_client_meta`.
            turn_client_meta.update(reply_stamp)
            message.reply_stamp = turn_client_meta  # a stamp handed over later lands here
            if is_social_room_payload(data):
                turn_client_meta.update(
                    social_room_client_meta(
                        payload=data,
                        route_debug=route_debug,
                        trace_verb=trace_verb,
                        memory_digest=None,
                    )
                )

            logger.info(f"WS Chat Request recall config: {recall_payload} session_id={session_id}")
            logger.info(
                "Routing resolved to mode: %s (verb: %s)",
                mode,
                trace_verb,
            )
            logger.info(
                "WS routing resolved mode=%s route_intent=%s verb=%s allowed_verbs=%s",
                chat_req.mode,
                chat_req.route_intent,
                chat_req.verb,
                len(((chat_req.options or {}).get("allowed_verbs") or [])),
            )
            logger.info(
                "WS Chat Request payload session_id=%s history_len=%s last_user_len=%s last_user_head=%r",
                session_id,
                len(history),
                len(transcript or ""),
                _log_head(transcript, 120),
            )
            logger.info(
                "hub_egress corr=%s sid=%s mode=%s verb=%s route_intent=%s allowed_verbs=%s packs=%s",
                trace_id,
                session_id,
                chat_req.mode,
                chat_req.verb,
                (chat_req.options or {}).get("route_intent") or "none",
                len(((chat_req.options or {}).get("allowed_verbs") or [])),
                chat_req.packs or [],
            )
            logger.info(
                "hub_context_messages corr=%s sid=%s mode=%s count=%s roles=%s",
                trace_id,
                session_id,
                chat_req.mode,
                len(chat_req.messages or []),
                [m.role if hasattr(m, "role") else m.get("role") for m in (chat_req.messages or [])][:12],
            )
            _log_hub_route_decision(
                corr_id=trace_id,
                session_id=session_id,
                route_debug=route_debug,
                user_prompt=transcript,
            )

            # ─── Hub presence (best-effort, never blocks chat) ──────────────────
            # One timestamp per turn; mirrors a liveness snapshot for self-state.
            try:
                from scripts.hub_presence import record_turn

                record_turn()
            except Exception:
                pass

            substrate_summary = None
            substrate_snapshot = None
            pre_turn_bundle = None

            if settings.ENABLE_PRE_TURN_APPRAISAL:
                from scripts.pre_turn_appraisal_wiring import run_pre_turn_appraisal_wiring

                continuity_messages = [
                    m.model_dump(mode="json") if hasattr(m, "model_dump") else m
                    for m in (chat_req.messages or [])
                ]
                substrate_summary, pre_turn_bundle = await run_pre_turn_appraisal_wiring(
                    chat_req,
                    bus=bus,
                    correlation_id=trace_id,
                    session_id=str(session_id or "anonymous"),
                    continuity_messages=continuity_messages or [{"role": "user", "content": transcript}],
                    user_prompt=transcript,
                    paradigms=settings.PRE_TURN_APPRAISAL_PARADIGMS,
                    timeout_ms=settings.PRE_TURN_APPRAISAL_TIMEOUT_MS,
                )
            else:
                substrate_summary, substrate_snapshot = run_substrate_effect_pipeline(
                    turn_id=trace_id,
                    message_id=None,
                    user_text=transcript,
                    source_id=str(session_id or "anonymous"),
                    contract_before={"mode": "default"},
                )
                attach_repair_pressure_contract(
                    chat_req,
                    substrate_snapshot,
                    enabled=settings.ENABLE_REPAIR_PRESSURE_SPEECH_WIRING,
                )

            if substrate_summary is not None:
                logger.info(
                    "substrate_effect_attached ws corr=%s level=%s changed=%s",
                    trace_id,
                    substrate_summary.get("level_label"),
                    substrate_summary.get("changed_behavior"),
                )

            # Chat grammar trace (fail-open, behind PUBLISH_HUB_CHAT_GRAMMAR env flag)
            if bus and settings.PUBLISH_HUB_CHAT_GRAMMAR:
                try:
                    from scripts.grammar_emit import build_chat_turn_grammar_events
                    from scripts.grammar_publish import publish_hub_chat_grammar_trace
                    from scripts.pre_turn_appraisal_wiring import repair_pressure_grammar_scalars

                    from orion.substrate.appraisal.contract import is_repair_signal

                    repair_pressure_level, repair_pressure_confidence = repair_pressure_grammar_scalars(
                        pre_turn_bundle=pre_turn_bundle,
                        substrate_summary=substrate_summary,
                    )
                    _chat_grammar_events = build_chat_turn_grammar_events(
                        turn_id=trace_id,
                        session_id=str(session_id or "anonymous"),
                        node_id=settings.NODE_NAME,
                        word_count=len((transcript or "").split()),
                        repair_pressure_level=repair_pressure_level,
                        repair_pressure_confidence=repair_pressure_confidence,
                        # Same rule as the unified turn (turn_orchestrator):
                        # real repair pressure only, sub-floor readings on
                        # their own atom.
                        has_repair_signal=(
                            substrate_summary is not None
                            and is_repair_signal(repair_pressure_level)
                        ),
                        has_repair_pressure_reading=substrate_summary is not None,
                    )
                    _schedule_publish(
                        publish_hub_chat_grammar_trace(
                            bus,
                            _chat_grammar_events,
                            correlation_id=trace_id,
                            channel=settings.GRAMMAR_EVENT_CHANNEL,
                            enabled=True,
                        ),
                        "chat.grammar",
                    )
                except Exception:
                    logger.warning("hub_chat_grammar_wire_failed corr=%s", trace_id, exc_info=True)

            if diagnostic:
                logger.info("WS outbound CortexChatRequest corr=%s payload=%s", trace_id, chat_req.model_dump(mode="json"))

            _rec_tape_req(
                corr_id=trace_id,
                session_id=session_id,
                mode=mode,
                use_recall=use_recall,
                recall_profile=recall_payload.get("profile"),
                user_head=_log_head(transcript, 80),
                no_write=no_write,
            )
            # Publish the inbound user message into chat history
            if bus and not no_write:
                user_env = build_chat_history_envelope(
                    content=transcript,
                    role="user",
                    session_id=publish_session_id,
                    correlation_id=trace_id,
                    speaker=data.get("user_id") or "user",
                    tags=[mode],
                    message_id=f"{trace_id}:user",
                    memory_status="accepted",
                    memory_tier="ephemeral",
                    client_meta=turn_client_meta,
                    timestamp=message.received_at,
                    turn_origin=str(data.get("turn_origin") or "").strip() or None,
                )
                _schedule_publish(publish_chat_history(bus, [user_env]), "chat.history user")


            orion_response_text = ""
            memory_digest = None
            recall_debug = None
            agent_trace = None
            workflow = None
            autonomy_payload: Dict[str, Any] = {}
            metacog_traces: List[Dict[str, Any]] = []
            reasoning_content: Optional[str] = None
            inline_think_content: Optional[str] = None
            thinking_source: str = "none"
            explicit_reasoning_trace: Optional[Dict[str, Any]] = None
            workflow_metadata_only = False
            resp = None
            cortex_result_dump: Dict[str, Any] = {}
            try:
                logger.info("voice.chat.start corr=%s session_id=%s", trace_id, session_id)
                resp: CortexChatResult = await cortex_client.chat(chat_req, correlation_id=trace_id)
                orion_response_text = hub_effective_chat_text(resp)
                if resp.cortex_result and isinstance(resp.cortex_result.recall_debug, dict):
                    recall_debug = resp.cortex_result.recall_debug
                    memory_digest = recall_debug.get("memory_digest")
                agent_trace = extract_agent_trace_payload(resp.cortex_result)
                cortex_result_dump = (
                    resp.cortex_result.model_dump(mode="json")
                    if getattr(resp, "cortex_result", None) is not None and hasattr(resp.cortex_result, "model_dump")
                    else {}
                )
                raw_traces = getattr(resp.cortex_result, "metacog_traces", None)
                if isinstance(raw_traces, list):
                    metacog_traces = [t for t in raw_traces if isinstance(t, dict)]
                gateway_meta = resp.cortex_result.metadata if resp.cortex_result and isinstance(resp.cortex_result.metadata, dict) else {}
                explicit_reasoning_trace = (
                    cortex_result_dump.get("reasoning_trace")
                    if isinstance(cortex_result_dump, dict) and isinstance(cortex_result_dump.get("reasoning_trace"), dict)
                    else None
                )
                reasoning_content = (
                    (gateway_meta or {}).get("reasoning_content")
                    or (cortex_result_dump.get("reasoning_content") if isinstance(cortex_result_dump, dict) else None)
                    or (((cortex_result_dump.get("raw") or {}).get("reasoning_content")) if isinstance(cortex_result_dump.get("raw"), dict) else None)
                )
                inline_think_content = (
                    (gateway_meta or {}).get("inline_think_content")
                    or (cortex_result_dump.get("inline_think_content") if isinstance(cortex_result_dump, dict) else None)
                )
                raw_thinking_source = (
                    (gateway_meta or {}).get("thinking_source")
                    or (cortex_result_dump.get("thinking_source") if isinstance(cortex_result_dump, dict) else None)
                )
                if isinstance(raw_thinking_source, str) and raw_thinking_source.strip():
                    thinking_source = raw_thinking_source.strip()
                elif isinstance(reasoning_content, str) and reasoning_content.strip():
                    thinking_source = "provider_reasoning"
                elif isinstance(inline_think_content, str) and inline_think_content.strip():
                    thinking_source = "inline_think_full_block"
                if reasoning_content and not (isinstance(explicit_reasoning_trace, dict) and str(explicit_reasoning_trace.get("content") or "").strip()):
                    explicit_reasoning_trace = {
                        "trace_role": "reasoning",
                        "trace_stage": "post_answer",
                        "content": str(reasoning_content).strip(),
                        "metadata": {"source": "hub_reasoning_content_fallback"},
                    }
                trace_content = explicit_reasoning_trace.get("content") if isinstance(explicit_reasoning_trace, dict) else None
                print(
                    "===THINK_HOP=== hop=hub_in "
                    f"corr={trace_id} "
                    f"keys={sorted(cortex_result_dump.keys()) if isinstance(cortex_result_dump, dict) else []} "
                    f"reasoning_len={len(reasoning_content) if isinstance(reasoning_content, str) else 0} "
                    f"inline_think_len={len(inline_think_content) if isinstance(inline_think_content, str) else 0} "
                    f"thinking_source={thinking_source} "
                    f"trace_len={len(trace_content) if isinstance(trace_content, str) else 0} "
                    f"provider_reasoning_available={(gateway_meta or {}).get('provider_reasoning_available') if isinstance(gateway_meta, dict) else None} "
                    f"inline_think_extracted={(gateway_meta or {}).get('inline_think_extracted') if isinstance(gateway_meta, dict) else None} "
                    f"metacog_count={len(metacog_traces) if metacog_traces else 0} "
                    f"preview={_preview_text(reasoning_content or trace_content)}",
                    flush=True,
                )
                selected_reasoning_trace, selected_reasoning_source = select_reasoning_trace_for_history(
                    correlation_id=trace_id,
                    reasoning_trace=explicit_reasoning_trace,
                    metacog_traces=metacog_traces,
                    reasoning_content=reasoning_content,
                    session_id=publish_session_id,
                    message_id=f"{trace_id}:assistant",
                    model=((gateway_meta or {}).get("model") if isinstance(gateway_meta, dict) else None),
                )
                explicit_reasoning_trace = selected_reasoning_trace
                if _thought_debug_enabled():
                    first_trace = metacog_traces[0] if metacog_traces else {}
                    logger.info(
                        "THOUGHT_DEBUG_HUB stage=ws_ingress_shape corr=%s keys=%s shape=%s",
                        trace_id,
                        sorted(list(cortex_result_dump.keys())) if isinstance(cortex_result_dump, dict) else [],
                        {
                            "reasoning_content_exists": bool(str(reasoning_content or "").strip()),
                            "reasoning_content_len": _debug_len(reasoning_content),
                            "inline_think_content_exists": bool(str(inline_think_content or "").strip()),
                            "inline_think_content_len": _debug_len(inline_think_content),
                            "thinking_source": thinking_source,
                            "reasoning_trace_exists": bool(explicit_reasoning_trace),
                            "reasoning_trace_content_len": _debug_len((explicit_reasoning_trace or {}).get("content") if isinstance(explicit_reasoning_trace, dict) else None),
                            "metacog_traces_exists": bool(metacog_traces),
                            "metacog_first_trace_role": first_trace.get("trace_role") if isinstance(first_trace, dict) else None,
                            "metacog_first_trace_stage": first_trace.get("trace_stage") if isinstance(first_trace, dict) else None,
                            "metacog_first_trace_content_len": _debug_len(first_trace.get("content") if isinstance(first_trace, dict) else None),
                            "selected_reasoning_source": selected_reasoning_source,
                        },
                    )
                logger.info(
                    "hub_metacog_received corr=%s source=ws traces=%s",
                    trace_id,
                    len(metacog_traces),
                )
                workflow = extract_workflow_payload(resp.cortex_result)
                autonomy_payload = extract_autonomy_payload(resp.cortex_result)
                log_autonomy_payload_extraction(
                    correlation_id=trace_id,
                    cortex_result=resp.cortex_result,
                    payload=autonomy_payload if isinstance(autonomy_payload, dict) else {},
                    source="ws",
                )
                workflow_metadata_only = bool(
                    isinstance(workflow, dict)
                    and str(
                        workflow.get("id")
                        or workflow.get("workflow_id")
                        or workflow.get("raw_metadata", {}).get("workflow_id")
                        or ""
                    ).strip().lower() == "dream_cycle"
                )
                if workflow_metadata_only:
                    # Dream workflow is rendered as card-only metadata in Hub.
                    orion_response_text = ""
                if isinstance(workflow, dict):
                    logger.info(
                        "hub_workflow_response corr=%s workflow_id=%s status=%s scheduled_count=%s persisted_count=%s rendered_path=%s source=ws",
                        trace_id,
                        workflow.get("workflow_id"),
                        workflow.get("status"),
                        len(workflow.get("scheduled") or []),
                        len(workflow.get("persisted") or []),
                        "scheduled_confirmation" if len(workflow.get("scheduled") or []) else "immediate_or_unscheduled",
                    )
                else:
                    workflow_metadata_only = False
                # If the model echoes "Orion:" due to our prompt format, strip it.
                s = (orion_response_text or "").lstrip()
                if s.startswith("Orion:"):
                    orion_response_text = s[len("Orion:"):].lstrip()
                logger.info(
                    "voice.chat.done corr=%s session_id=%s response_len=%d",
                    trace_id,
                    session_id,
                    len(orion_response_text or ""),
                )
                if resp is not None and hasattr(resp, "cortex_result") and resp.cortex_result:
                    trace_verb = str(
                        ((resp.cortex_result.metadata or {}).get("trace_verb") if isinstance(resp.cortex_result.metadata, dict) else None)
                        or resp.cortex_result.verb
                        or trace_verb
                    )
            except Exception as e:
                logger.error("voice.chat.error corr=%s session_id=%s err=%s", trace_id, session_id, e)
                err_payload = await _with_biometrics(
                    {"error": f"Chat failed: {str(e)}", "state": "idle"},
                    cache=biometrics_cache,
                )
                if not await _safe_ws_send_json(websocket, err_payload):
                    logger.info("chat_rpc_error_not_delivered_ws_closed corr=%s", trace_id)
                continue

            # 3. Response & Logging
            recall_count = 0
            backend_counts = None
            if isinstance(recall_debug, dict):
                recall_count = int(recall_debug.get("count") or 0)
                backend_counts = recall_debug.get("backend_counts")
                if backend_counts is None and isinstance(recall_debug.get("debug"), dict):
                    backend_counts = recall_debug["debug"].get("backend_counts")
            memory_used = False
            cortex_res = resp.cortex_result if resp is not None and getattr(resp, "cortex_result", None) else None
            if cortex_res is not None:
                memory_used = bool(getattr(cortex_res, "memory_used", False))
            if not memory_used:
                memory_used = bool(recall_count)
            ingress_status = getattr(cortex_res, "status", None) if cortex_res is not None else None
            logger.info(
                "hub_ingress_result corr=%s sid=%s mode=%s status=%s final_len=%s memory_used=%s recall_count=%s",
                trace_id,
                session_id,
                mode,
                ingress_status,
                len(orion_response_text or ""),
                memory_used,
                recall_count,
            )
            _rec_tape_rsp(
                corr_id=trace_id,
                memory_used=memory_used,
                recall_count=recall_count,
                backend_counts=backend_counts,
                memory_digest=memory_digest,
            )
            try:
                from scripts.api_routes import record_chat_turn_pressure_telemetry

                record_chat_turn_pressure_telemetry(
                    correlation_id=trace_id,
                    route_debug=route_debug,
                    autonomy_payload=autonomy_payload if isinstance(autonomy_payload, dict) else {},
                    recall_debug=recall_debug if isinstance(recall_debug, dict) else {},
                    source_event_id=f"chat_result_ws:{trace_id}",
                )
            except Exception as exc:
                logger.warning("ws_pressure_telemetry_record_failed corr=%s error=%s", trace_id, exc)
            cortex_corr_id = (
                getattr(resp.cortex_result, "correlation_id", None)
                if resp is not None and resp.cortex_result
                else None
            )
            raw_meta = cortex_result_dump.get("metadata") if isinstance(cortex_result_dump, dict) else {}
            root_corr = raw_meta.get("root_correlation_id") if isinstance(raw_meta, dict) else None
            from scripts.api_routes import _chat_turn_trace_linkage

            trace_linkage = _chat_turn_trace_linkage(
                hub_corr_id=str(trace_id),
                cortex_corr_id=cortex_corr_id,
                root_correlation_id=str(root_corr).strip() if root_corr else None,
            )
            if is_social_room_payload(data):
                _social_room_id = str((data.get("external_room") or {}).get("room_id") or "").strip()
                if _social_room_id and route_debug:
                    social_room_inspection_cache.store(_social_room_id, route_debug)
            ws_payload = {
                "llm_response": orion_response_text,
                # Parity with HTTP /api/chat: lets the UI coalesce if primary string ever lags `raw.final_text`
                "raw": cortex_result_dump if isinstance(cortex_result_dump, dict) else {},
                "mode": mode,
                "correlation_id": trace_id,
                "trace_linkage": trace_linkage,
                "memory_digest": memory_digest,
                "memory_used": memory_used,
                "recall_debug": recall_debug,
                "agent_trace": agent_trace,
                "workflow": workflow,
                "workflow_metadata_only": workflow_metadata_only,
                "no_write": no_write,
                "routing_debug": route_debug,
                "metacog_traces": metacog_traces,
                "reasoning_content": reasoning_content,
                "inline_think_content": inline_think_content,
                "thinking_source": thinking_source,
                "reasoning_trace": explicit_reasoning_trace,
                **autonomy_payload,
            }
            if substrate_summary is not None:
                ws_payload["substrate_effect_summary"] = substrate_summary
            if mode == "council" or settings.HUB_DEBUG_COUNCIL:
                council_debug = _extract_council_debug_from_result(resp)
                if council_debug:
                    ws_payload["council_debug"] = council_debug
            await page.send_json(await _with_biometrics(ws_payload, cache=biometrics_cache))

            # NO AUTO-INVITE TO CLAUDE HERE, DELIBERATELY. Removed 2026-09-08
            # on Juniper's call: this block used to ship every Orion reply --
            # and Juniper's own preceding message -- to `orion-room-companion`
            # so Claude could react to it. Her words: "I just dont want all my
            # private chat turns going to claude ... like it was incorrectly
            # designed initially."
            #
            # It billed a Claude call per chat turn (a `[pass]` costs the same
            # tokens as a reply), and it inverted the room: Claude reacted to
            # Orion instead of Orion choosing to reach out. Orion can still
            # invite Claude -- the "Ask Claude" button (api_routes.py), and the
            # endogenous stuck-prior trigger in orion/autonomy/
            # ask_claude_trigger.py once it is armed. Both are deliberate acts
            # with a subject; this was a firehose.
            #
            # If you are adding a Claude call back into the live chat path,
            # that is a cognition/privacy change and needs Juniper first
            # (CLAUDE.md 0A, proposal mode).

            # Log to SQL (Best Effort) & Trigger Introspection
            if bus and not no_write and not workflow_metadata_only:
                enriched_client_meta = dict(turn_client_meta)
                selected_reasoning_trace = explicit_reasoning_trace
                try:
                    from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

                    if is_social_room_payload(data):
                        enriched_client_meta.update(
                            social_room_client_meta(
                                payload=data,
                                route_debug=route_debug,
                                trace_verb=trace_verb,
                                memory_digest=memory_digest,
                            )
                        )

                    # Extract rich metadata
                    gateway_meta = {}
                    if resp is not None and hasattr(resp, "cortex_result") and resp.cortex_result:
                        gateway_meta = resp.cortex_result.metadata or {}

                    # Include trace_verb in spark_meta for the Visualizer
                    spark_meta = {
                        "mode": mode,
                        "trace_verb": trace_verb,
                        "use_recall": use_recall,
                        "reasoning_content": reasoning_content,
                        "inline_think_content": inline_think_content,
                        "thinking_source": thinking_source,
                        "thought_capture_step": "llm_chat_general" if str(trace_verb or "").strip() == "chat_general" else None,
                        **(gateway_meta if isinstance(gateway_meta, dict) else {}),
                    }

                    chat_row = {
                        "id": trace_id,
                        "correlation_id": trace_id,
                        "source": "hub_ws",
                        "prompt": transcript,
                        "response": orion_response_text,
                        "user_id": data.get("user_id"),
                        "session_id": data.get("session_id"),
                        "spark_meta": spark_meta,
                    }
                    selected_reasoning_trace, _ = select_reasoning_trace_for_history(
                        correlation_id=trace_id,
                        reasoning_trace=explicit_reasoning_trace,
                        metacog_traces=metacog_traces,
                        reasoning_content=reasoning_content,
                        session_id=publish_session_id,
                        message_id=f"{trace_id}:assistant",
                        model=((gateway_meta or {}).get("model") if isinstance(gateway_meta, dict) else None),
                    )
                    if _thought_debug_enabled():
                        logger.info(
                            "THOUGHT_DEBUG_HUB stage=ws_chat_history_turn_payload corr=%s keys=%s shape=%s",
                            trace_id,
                            sorted(list((selected_reasoning_trace or {}).keys())) if isinstance(selected_reasoning_trace, dict) else [],
                            {
                                "reasoning_trace_exists": bool(selected_reasoning_trace),
                                "reasoning_trace_content_len": _debug_len((selected_reasoning_trace or {}).get("content") if isinstance(selected_reasoning_trace, dict) else None),
                                "reasoning_content_exists": bool(str(reasoning_content or "").strip()),
                                "reasoning_content_len": _debug_len(reasoning_content),
                                "inline_think_content_exists": bool(str(inline_think_content or "").strip()),
                                "inline_think_content_len": _debug_len(inline_think_content),
                                "thinking_source": thinking_source,
                                "metacog_traces_exists": bool(metacog_traces),
                            },
                        )

                    # 1. SQL Log (turn-level row: prompt + response)
                    env_turn = build_chat_turn_envelope(
                        prompt=transcript,
                        response=orion_response_text,
                        session_id=publish_session_id,
                        correlation_id=trace_id,
                        user_id=data.get("user_id"),
                        response_identity=(
                            ((gateway_meta or {}).get("model") or (gateway_meta or {}).get("fcc_model_label"))
                            if isinstance(gateway_meta, dict)
                            else None
                        ),
                        source_label="hub_ws",
                        spark_meta=spark_meta,
                        turn_id=trace_id,
                        memory_status="accepted",
                        memory_tier="ephemeral",
                        client_meta=enriched_client_meta,
                        reasoning_content=reasoning_content,
                        inline_think_content=inline_think_content,
                        thinking_source=thinking_source,
                        reasoning_trace=selected_reasoning_trace,
                        # Issue #5034: car_voice / typed stamped at the car
                        # claim gate; None for browser turns.
                        turn_origin=str(data.get("turn_origin") or "").strip() or None,
                    )
                    wrote_chat_history = bool(bus) and (not no_write)
                    if str(trace_verb or "").strip() == "chat_general":
                        logger.info(
                            "chat_general_thought_capture corr=%s step=llm_chat_general think_len=%s source=%s wrote_chat_history=%s",
                            trace_id,
                            len(str(inline_think_content or "").strip()),
                            thinking_source,
                            wrote_chat_history,
                        )
                    _schedule_publish(publish_chat_turn(bus, env_turn), "chat.history turn")
                    logger.info("Published chat.history turn row -> %s", settings.chat_history_turn_channel)
                    if metacog_traces:
                        from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef

                        for trace in metacog_traces:
                            coerced_trace = _coerce_metacog_trace(trace)
                            if coerced_trace is None:
                                continue
                            trace_debug = trace if isinstance(trace, dict) else coerced_trace.model_dump(mode="json")
                            if _thought_debug_enabled():
                                logger.info(
                                    "THOUGHT_DEBUG_METACOG_PUB stage=hub_ws_prepare corr=%s trace_role=%s trace_stage=%s model=%s content_len=%s content_snippet=%r",
                                    trace_id,
                                    trace_debug.get("trace_role") or trace_debug.get("role"),
                                    trace_debug.get("trace_stage") or trace_debug.get("stage"),
                                    trace_debug.get("model"),
                                    _debug_len(trace_debug.get("content")),
                                    _debug_snippet(trace_debug.get("content")),
                                )
                            trace_env = BaseEnvelope(
                                kind="metacognitive.trace.v1",
                                source=ServiceRef(
                                    name=settings.SERVICE_NAME,
                                    node=settings.NODE_NAME,
                                    version=settings.SERVICE_VERSION,
                                ),
                                correlation_id=trace_id,
                                payload=coerced_trace,
                            )
                            _schedule_publish(bus.publish("orion:metacog:trace", trace_env), "metacog.trace")
                        if _thought_debug_enabled() and not any(isinstance(t, dict) for t in metacog_traces):
                            logger.info("THOUGHT_DEBUG_METACOG_PUB stage=hub_ws_skipped corr=%s reason=no_valid_trace_dicts", trace_id)
                        logger.info(
                            "hub_metacog_published corr=%s source=ws channel=%s traces=%s",
                            trace_id,
                            "orion:metacog:trace",
                            len(metacog_traces),
                        )
                    if is_social_room_payload(data):
                        _schedule_publish(
                            publish_social_room_turn(
                                bus,
                                prompt=transcript,
                                response=orion_response_text,
                                session_id=publish_session_id,
                                correlation_id=trace_id,
                                user_id=data.get("user_id"),
                                source_label="hub_ws",
                                recall_profile=recall_payload.get("profile"),
                                trace_verb=trace_verb,
                                client_meta=enriched_client_meta,
                                memory_digest=memory_digest,
                            ),
                            "chat.social turn",
                        )
                    # 2026-07-28: spark.candidate publish removed (spark-
                    # introspector retirement). This chat-history/chat-turn
                    # publish above already feeds orion-vector-host's real
                    # OrionTissue physics feed (app/tissue_feed.py) in-process
                    # on every semantic upsert -- no separate candidate event
                    # is needed to drive the Cognitive EKG anymore.

                except Exception as e:
                    logger.warning(f"Failed to log/introspect chat: {e}")

                # Publish assistant reply into chat history
                try:
                    gateway_meta = {}
                    if resp is not None and hasattr(resp, "cortex_result") and resp.cortex_result:
                        gateway_meta = resp.cortex_result.metadata or {}
                    history_correlation_id = trace_id
                    if resp is not None and hasattr(resp, "cortex_result") and resp.cortex_result:
                        history_correlation_id = (
                            getattr(resp.cortex_result, "correlation_id", None) or trace_id
                        )
                    selected_reasoning_trace, _ = select_reasoning_trace_for_history(
                        correlation_id=trace_id,
                        reasoning_trace=explicit_reasoning_trace,
                        metacog_traces=metacog_traces,
                        reasoning_content=reasoning_content,
                        session_id=publish_session_id,
                        message_id=f"{trace_id}:assistant",
                        model=((gateway_meta or {}).get("model") if isinstance(gateway_meta, dict) else None),
                    )
                    assistant_env = build_chat_history_envelope(
                        content=orion_response_text,
                        role="assistant",
                        session_id=publish_session_id,
                        correlation_id=history_correlation_id,
                        speaker=gateway_meta.get("speaker") or settings.SERVICE_NAME,
                        model=gateway_meta.get("model") or gateway_meta.get("fcc_model_label"),
                        provider=gateway_meta.get("provider"),
                        tags=[mode, trace_verb],
                        message_id=f"{trace_id}:assistant",
                        memory_status="accepted",
                        memory_tier="ephemeral",
                        client_meta=enriched_client_meta,
                        reasoning_trace=selected_reasoning_trace,
                    )
                    _schedule_publish(publish_chat_history(bus, [assistant_env]), "chat.history assistant")
                except Exception as e:
                    logger.warning("Failed to publish assistant chat history: %s", e, exc_info=True)

            # 4. TTS
            will_tts = dispatch_tts_reply(
                text=orion_response_text,
                disable_tts=disable_tts,
                tts_client=tts_client,
                tts_q=tts_q,
                correlation_id=trace_id,
                session_id=session_id,
                lane="classic",
                extra_gate=not workflow_metadata_only,
                may_say=message.door.voice(orion_response_text or "") if message.door is not None else None,
                log_extra={"workflow_metadata_only": workflow_metadata_only},
            )
            explore_talk.note_car_turn_dispatch(
                connection_id, will_tts, correlation_id=trace_id
            )
            if not will_tts and not disable_tts and orion_response_text:
                tts_debug_payload = await _with_biometrics(
                    {
                        "tts_debug": {
                            "stage": "hub_decision",
                            "will_tts": False,
                            "response_len": len(orion_response_text or ""),
                            "workflow_metadata_only": workflow_metadata_only,
                            "disable_tts": disable_tts,
                            "has_tts_client": bool(tts_client),
                        },
                    },
                    cache=biometrics_cache,
                )
                if not await _safe_ws_send_json(websocket, tts_debug_payload):
                    continue

            if orion_response_text and not workflow_metadata_only:
                message.answered = append_live_assistant_reply(history, orion_response_text, answering=her_item)

            # Keep history bounded (system + last 2*turns messages). Shared
            # with the unified lane above; also fixes the old inline slice,
            # which for turns=0 re-added the whole list instead of bounding.
            trim_history_window(history, turns)
            await page.send_json(await _with_biometrics({"state": "idle"}, cache=biometrics_cache))

    async def _report_lane_crash(lane: Lane, exc: Exception) -> None:
        """One turn failed. Before lanes this closed the whole socket; now only that turn ends."""
        corr = lane.active_turn.get("correlation_id")
        if corr:
            await cancel_in_flight_turn(
                bus=rpc_bus or bus,
                correlation_id=str(corr),
                kind=str(lane.active_turn.get("kind") or "orion"),
                reason="ws_error",
            )
        failed = lane.current.correlation_id if lane.current is not None else None
        await _safe_ws_send_json(
            websocket,
            await _with_biometrics(
                {"type": "turn_error", "phase": "hub", "error": "hub_turn_failed", "correlation_id": failed,
                 "state": "idle"},
                cache=biometrics_cache,
            ),
        )

    car_playback_during_turn = False

    def _note_connection_idle() -> None:
        nonlocal car_playback_during_turn
        if endogenous_outreach is not None:
            endogenous_outreach.note_idle(connection_id)
        if car_playback_during_turn:
            car_playback_during_turn = False
            explore_talk.note_playback_done(connection_id)
        explore_talk.note_turns_over(connection_id)

    lanes = ConnectionLanes(
        run_lane=_run_lane,
        send=lambda frame: _safe_ws_send_json(websocket, frame),
        on_crash=_report_lane_crash,
        on_idle=_note_connection_idle,
        # Words from the car have their own session, which no page has open.
        on_drop=lambda message: None if message.door else _keep_unanswered_voice(message, connection_id=connection_id),
        on_end=_note_end,
        take_back=lambda message: interjections.withdraw(message, bus=rpc_bus or bus, settings=settings),
    )
    lanes.history = history
    # The stop endpoint and the car's quiet clock find this connection's turns here.
    _ACTIVE_TURNS_BY_CONNECTION[connection_id] = lanes

    try:
        while True:
            # The reader. It never waits for a turn: a chat message goes to its
            # compute lane at the bottom of this loop and the next read follows.
            #
            # Idle marker for endogenous outreach, for a message that starts no
            # turn (every `continue` below passes through here). With a turn
            # running or waiting in any lane the socket stays busy, and the last
            # one to finish marks it idle. Paired with note_busy() just below.
            if lanes.idle:
                _note_connection_idle()
            raw = await websocket.receive_text()
            if presence_state:
                presence_state.heartbeat()
            try:
                data: Dict[str, Any] = json.loads(raw)
            except json.JSONDecodeError:
                continue
            # Which lane her words came in by is Hub's to say, on the car's checked socket below. A client that names one
            # itself would pass for her at the car, and its reply's promises would be held as made to her.
            if isinstance(data, dict):
                data.pop("turn_origin", None)
            door = None

            # What the page did with a continuer. Not a message of hers: it starts no turn and marks nothing busy.
            if isinstance(data, dict) and data.get("type") == "continuer_report":
                continuers.report(connection_id, data)
                continue
            if isinstance(data, dict) and data.get("type") == "voice_unanswered_shown":
                _drop_unanswered_voice(data.get("ids"))
                continue

            # Explore-talk car claim (issue #5035). `audio_origin=car` is a
            # client claim on a socket /ws accepts with no credential check;
            # it is never authority by itself. The host check is the peer IP
            # against HUB_EXPLORE_TALK_CAR_IPS (empty = refuse every claim).
            # A refused claim keeps the socket as an ordinary socket -- it
            # does not join the thread as the car, is not registered with
            # outreach/notifications/room relay, and never reaches the quiet
            # clock. The lease id is a separate field (car_lease_id), never
            # the chat session_id.
            if (str(data.get("audio_origin") or "").strip() == "car"
                    or explore_talk.is_car_socket(connection_id)):
                if str(data.get("type") or "").strip() == "playback_done":
                    if explore_talk.is_car_socket(connection_id):
                        _car_part_reported(data)
                    if quick_ack.is_speech_id(data.get("correlation_id")):
                        pass    # an ack or a mutter: no part of a reply, so it starts no quiet
                    elif continuers.is_id(data.get("correlation_id")):
                        # Not a part of a reply: it starts no quiet and closes no line.
                        continuers.report(connection_id, data, from_car=True)
                    elif explore_talk.is_car_socket(connection_id):
                        def _chunk_int(key: str) -> Optional[int]:
                            v = data.get(key)
                            return v if isinstance(v, int) and not isinstance(v, bool) else None
                        explore_talk.note_device_playback(
                            connection_id,
                            ok=bool(data.get("ok")),
                            correlation_id=str(data.get("correlation_id") or "").strip() or None,
                            chunk_index=_chunk_int("chunk_index"),
                            chunk_total=_chunk_int("chunk_total"),
                            device=str(data.get("device") or "").strip() or None,
                            failed_because="dropped" if data.get("reason") == "dropped" else "aplay_failed",
                            # Her turn cleared the quiet clock. An older reply still playing must not
                            # start it again under her; it starts when her turn is over.
                            start_quiet=lanes.idle,
                        )
                        car_playback_during_turn |= bool(data.get("ok")) and not lanes.idle
                    continue
                if not bool(getattr(settings, "HUB_EXPLORE_TALK_ENABLED", False)):
                    explore_talk.refuse_car_claim(
                        connection_id, reason="switch_off", peer=client_meta.get("client_host"),
                    )
                    await _safe_ws_send_json(websocket, {
                        "error": "Car audio is off (HUB_EXPLORE_TALK_ENABLED=false).",
                        "state": "idle",
                    })
                    logger.info("explore_talk_car_claim_refused reason=switch_off conn=%s", connection_id)
                    continue
                if not explore_talk.car_host_allowed(
                    client_meta.get("client_host"),
                    str(getattr(settings, "HUB_EXPLORE_TALK_CAR_IPS", "") or ""),
                ):
                    explore_talk.refuse_car_claim(
                        connection_id, reason="host", peer=client_meta.get("client_host"),
                    )
                    await _safe_ws_send_json(websocket, {
                        "error": "Car claim refused: this host is not the car.",
                        "state": "idle",
                    })
                    logger.warning(
                        "explore_talk_car_claim_refused reason=host conn=%s peer=%r",
                        connection_id, client_meta.get("client_host"),
                    )
                    continue
                if not explore_talk.is_car_socket(connection_id):
                    _CAR_SOCKETS[connection_id] = {
                        "websocket": websocket,
                        "tts_q": tts_q,
                        "lease_id": str(data.get("car_lease_id") or "").strip() or None,
                    }
                    explore_talk.register_car_socket(
                        connection_id, lease_id=_CAR_SOCKETS[connection_id]["lease_id"],
                    )
                    logger.info(
                        "explore_talk_car_socket_accepted conn=%s peer=%s lease=%s",
                        connection_id, client_meta.get("client_host"),
                        _CAR_SOCKETS[connection_id]["lease_id"],
                    )
                if car_door.on():
                    # Who is there is Hub's to say (scripts/car_door.py), and so is the session. Of the message only what a car sends
                    # is read: a surface, a source or a no_write in it says nothing.
                    door = await car_door.message(
                        connection_id, speaks=any(data.get(k) for k in ("audio", "text_input", "text", "content")))
                    data = {k: data[k] for k in _CAR_FIELDS if k in data}
                    data["session_id"] = door.session_id
                    if door.no_write:
                        data["no_write"] = True
                    explore_talk.speaks_into(connection_id, door.session_id)
                else:
                    # A car socket speaks into her open browser thread, never its
                    # own id and never "unknown": resolve it here per message.
                    data["session_id"] = explore_talk.resolve_car_browser_session(connection_id)
                if not data["session_id"]:
                    await _safe_ws_send_json(websocket, {
                        "error": "No open browser thread; the car cannot start a turn.",
                        "state": "idle",
                    })
                    logger.info("explore_talk_car_turn_refused reason=no_browser_thread conn=%s", connection_id)
                    continue
                # Her held-talk turn during the quiet: her turn wins, the
                # clock waits for this reply's playback (note_playback_done).
                explore_talk.note_user_turn(
                    connection_id,
                    # car_hello comes through here too, and is not a turn of hers.
                    opens_turn=any(data.get(k) for k in ("audio", "text_input", "text", "content")),
                )
                if data.get("audio"):
                    data["turn_origin"] = explore_talk.TURN_ORIGIN_CAR_VOICE
                elif data.get("text_input") or data.get("text") or data.get("content"):
                    data["turn_origin"] = explore_talk.TURN_ORIGIN_TYPED
                # What she says at the car goes to Orion's full turn (Juniper, 2026-12-27). Hub decides it, here and
                # nowhere else: the car's program names no mode, and an older one on the Pi is right too.
                if any(data.get(k) for k in ("audio", "text_input", "text", "content")):
                    data["mode"] = "orion"
            if endogenous_outreach is not None:
                # Set for EVERY mode. active_turn["correlation_id"] is only
                # populated by the unified orion/agent lane, so the
                # UI's Quick / Story / Agent modes would otherwise look idle to
                # outreach for the whole duration of a real turn.
                endogenous_outreach.note_busy(connection_id)

            # Connect-time handshake carrying this tab's session_id. Handled
            # before any turn logic and never treated as a chat message: without
            # it, an open-but-idle tab is session-less to outreach (session_id
            # otherwise only arrives on an outbound message), so outreach posts
            # to its fallback session rather than the thread on screen.
            if str(data.get("type") or "").strip() == "session_hello":
                # A refused car claim must not join the fan-out on a later
                # handshake. Mail would play on the speaker.
                if explore_talk.car_claim_barred(connection_id):
                    logger.warning(
                        "explore_talk_car_claim_barred_hello conn=%s", connection_id,
                    )
                    continue
                # A session_hello handshake is a browser tab (a car socket
                # never sends one): this is where the outbound registries are
                # joined and where Hub learns her open thread for car turns.
                _register_outbound_registries()
                explore_talk.note_browser_session(connection_id, data.get("session_id"))
                if endogenous_outreach is not None:
                    endogenous_outreach.note_session(connection_id, data.get("session_id"))
                _rr = getattr(scripts.main, "room_claude_relay", None)
                if _rr is not None:
                    _rr.note_session(connection_id, data.get("session_id"))
                # Rebuild conversation context from persisted turns. `history`
                # is in-memory and scoped to this socket, so before this every
                # Hub restart silently discarded the running conversation -- and
                # build_continuity_messages has no fallback, so the next turn
                # went out with nothing but the current prompt. This handshake
                # is the first moment we know which thread the tab is in, which
                # makes it the right place to restore it.
                await _rehydrate_connection_history(
                    history, session_id=data.get("session_id")
                )
                logger.debug(
                    "ws_session_hello connection=%s session=%s",
                    connection_id,
                    data.get("session_id"),
                )
                await _resume_messages(data)
                if data.get("shows_unanswered_voice") is True:
                    _SHOWS_UNANSWERED_VOICE.add(connection_id)
                    await _tell_unanswered_voice(data.get("session_id"), lanes.tell)
                continue

            message = lanes.submit(
                lane_for_message(
                    data,
                    unified_enabled=bool(settings.ORION_UNIFIED_TURN_ENABLED),
                    parallel_enabled=bool(getattr(settings, "HUB_PARALLEL_LANE_TURNS_ENABLED", True)),
                ),
                data,
                can_stop=bool(settings.ORION_UNIFIED_TURN_ENABLED)
                and str(data.get("mode") or "").strip().lower() in ("orion", "agent"),
            )
            message.door = door
            if settings.HUB_LISTENER_FENCE_ENABLED is True and (_from_the_game_page(data) or is_third_party_room(data)):
                message.origin = None    # who it is gets asked when it is needed (_settle_game_player), or stays unknown
            if data.get("audio") and not (data.get("text_input") or data.get("text") or data.get("content")):
                message.hearing = _keep_task(asyncio.create_task(_hear(message)))
            elif _is_orion_chat(data):
                message.turn_id = str(uuid.uuid4())
                _start_beside(message, str(data.get("text_input") or data.get("text") or data.get("content") or ""), spoken=False)

    except WebSocketDisconnect:
        logger.info("Client disconnected.")
        await lanes.close()
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        # The reader failed, so nothing would hear this page again. Close it: the page reconnects.
        with contextlib.suppress(Exception):
            await websocket.close(code=1011)
        await lanes.close()
    finally:
        lanes.cancel()
        _ACTIVE_TURNS_BY_CONNECTION.pop(connection_id, None)
        _SHOWS_UNANSWERED_VOICE.discard(connection_id)
        # Explore-talk: a dropped car socket clears the quiet clock (a wifi
        # blip must not keep the old quiet running), and her open-thread
        # bookkeeping drops this socket either way.
        explore_talk.drop_car_socket(connection_id)
        explore_talk.drop_car_claim(connection_id)
        _CAR_SOCKETS.pop(connection_id, None)
        explore_talk.drop_browser_session(connection_id)
        continuers.forget_connection(connection_id)
        if endogenous_outreach is not None:
            endogenous_outreach.unregister_connection(connection_id)
        _room_relay = getattr(scripts.main, "room_claude_relay", None)
        if _room_relay is not None:
            _room_relay.unregister_connection(connection_id)
        drain_task.cancel()
        if notification_cache is not None:
            notification_cache.unregister_queue(tts_q)
        if presence_state:
            presence_state.disconnected()

# Verified car sockets (explore-talk, issue #5035): connection_id -> the pieces
# the quiet clock needs to run one line on that socket. Populated only after
# the host check passes; cleared on disconnect. A car socket is deliberately
# absent from notification_cache, endogenous_outreach, and room_claude_relay.
_CAR_SOCKETS: Dict[str, Dict[str, Any]] = {}

# The clock line's prompt. Deliberately one short question with no look: no
# path in this patch selects a body frame (issues #4768/#4744 stay open), so
# the line must not pretend Orion noticed something, and it never calls
# Retina POST /look or writes motion_observed. An empty reply is a failed
# tick, recorded as one.
_CAR_CLOCK_PROMPT = (
    "Quiet at the car. Say one short thing to Juniper: a question about what "
    "she wants next here. This turn took no fresh look from the car -- no "
    "camera frame was captured for it -- so do not say you just saw or "
    "noticed anything. One sentence, spoken aloud."
)


# The same line for whoever is there, when nobody has said that it is Juniper alone.
_CAR_CLOCK_PROMPT_FENCED = _CAR_CLOCK_PROMPT.replace("to Juniper: a question about what she wants next here",
                                                     "to whoever is there: a question about what they want next here")

# What the car's program sends (services/orion-body talk_client.py, talk_once.py), and typed words, which its socket may carry too.
_CAR_FIELDS = ("type", "audio", "audio_format", "format", "language", "audio_origin", "car_lease_id", "disable_tts", "client_audio_meta",
               "speech_ended_ms_ago", "client_turn_id", "text_input", "text", "content")


async def run_car_clock_line(
    *,
    connection_id: str,
    session_id: str,
    correlation_id: str,
    lease_id: Optional[str],
) -> str:
    """The quiet clock's runner (issue #5034 storage; spec: one normal chat
    turn in Juniper's open browser thread). Frames go to the car socket; the
    spoken reply is queued to that socket's tts_q like any voice reply, and
    drain_queue's note_playback_done re-arms the quiet. Returns the final
    text ("" = failed tick)."""
    import scripts.main

    entry = _CAR_SOCKETS.get(connection_id)
    if entry is None:
        return ""
    websocket = entry["websocket"]
    bus = scripts.main.bus
    cortex_client = scripts.main.cortex_client
    tts_client = scripts.main.tts_client
    biometrics_cache = scripts.main.biometrics_cache
    harness_step_relay = scripts.main.harness_step_relay
    rpc_bus = scripts.main.rpc_bus
    # Fresh context for this thread, same restore a reconnecting tab gets --
    # the car socket's own `history` is cold and must not leak into her line.
    history: List[Dict[str, Any]] = [
        {"role": "system", "content": mini_personality_summary()}
    ]
    door = await car_door.orions_own_line(connection_id) if car_door.on() else None
    prompt = _CAR_CLOCK_PROMPT_FENCED if door and door.fenced else _CAR_CLOCK_PROMPT
    if door is None:
        await _rehydrate_connection_history(history, session_id=session_id)
    else:
        session_id = door.session_id
        if not door.fenced:
            await _rehydrate_connection_history(history, session_id=explore_talk.live_browser_session())
            merge_live_lines(history, door.lines_with_her_alone())
    # Same guarded import shape as the live loop (issue #4407-era outage guard):
    # a broken import must not crash the clock task.
    from orion.hub.turn_orchestrator import run_unified_turn

    payload = {"mode": "orion", "audio_origin": "car", "car_lease_id": lease_id, "turn_origin": explore_talk.TURN_ORIGIN_CAR_CLOCK}
    row_meta: Dict[str, Any] = {"audio_origin": "car", "car_lease_id": lease_id}
    continuity = build_continuity_messages(
        history=history, latest_user_prompt=prompt, turns=int(settings.HUB_CONTEXT_TURNS), keep_timestamps=True)

    def speak(text: str) -> bool:
        if not text or websocket.client_state != WebSocketState.CONNECTED:
            return False
        will_tts = dispatch_tts_reply(
            text=text, disable_tts=False, tts_client=tts_client, tts_q=entry["tts_q"], correlation_id=correlation_id,
            session_id=session_id, lane="car_clock", may_say=door.voice(text) if door else None)
        # Review round 3 (Q1): register the line the moment it is dispatched.
        # If the car process dies before reporting even one chunk, the socket
        # drop still resolves this correlation_id as playback_line_unresolved
        # instead of the line vanishing from the denominator. Only when bytes
        # were actually queued: no TTS client means nothing was sent, and a
        # line nobody sent must not count in anyone's denominator.
        if will_tts:
            explore_talk.register_line_at_send(correlation_id, lease_id=lease_id, connection_id=connection_id)
            explore_talk.expect_playback_report(connection_id, correlation_id)
        return will_tts

    if door is not None:
        car_door.runs(door, correlation_id)
    with not_kept.keeping_nothing(door.not_kept if door else False):
        frames = await run_unified_turn(
            websocket,
            bus=bus,
            correlation_id=correlation_id,
            session_id=session_id,
            user_message=prompt,
            payload=payload,
            continuity_messages=continuity,
            with_biometrics=_with_biometrics,
            biometrics_cache=biometrics_cache,
            harness_rpc_bus=rpc_bus or bus,
            harness_step_relay=harness_step_relay,
            client_meta=row_meta,
            # Orion's own line, not a turn Juniper typed. None, NOT "orion" and
            # NOT "juniper": the same marking endogenous outreach uses for an
            # unsolicited Orion turn (see tests/test_mind_tier_by_caller.py). Only
            # two things key on utterance_origin=="orion" -- the curiosity
            # role-teach splice and the self-authored-subject stance note -- and
            # neither belongs in a one-sentence spoken question at the car. The
            # durable authorship record is turn_origin=car_clock on the chat row;
            # sql-writer's _memory_turn_initiator credits the line to Orion from
            # that column regardless of this field or the prompt text. Affect
            # capture never fires here: it lives in websocket_endpoint's turn block,
            # which this runner bypasses by calling run_unified_turn directly.
            utterance_origin=None,
            # Said to Juniper, in her thread. With the fence on: to whoever is at the car (scripts/car_door.py).
            listener=door.listener if door else juniper_alone(),
            at_the_door=door,
            caller_outside_docker=False,
            turn_origin=explore_talk.TURN_ORIGIN_CAR_CLOCK,
        )
        final_text = extract_unified_turn_final_text(frames) or ""
        speak(final_text)
    if door is not None and final_text:
        await door.replied(turn_id=correlation_id, words="", reply=final_text)
    return final_text


def car_turn_running() -> bool:
    """Any unfinished message on any socket -- the gate that keeps the next clock line
    from starting while a turn is in flight, or while her words are still being written out."""
    return any(not lanes.idle for lanes in _ACTIVE_TURNS_BY_CONNECTION.values())
