from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from orion.core.bus.async_service import OrionBusAsync
from orion.core.bus.bus_service_chassis import ChassisConfig, HeartbeatOnly
from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.consult.core import consult_id_from_room
from orion.core.bus.resilience import run_subscription
from orion.schemas.room_claude import (
    ExternalRoomResponderV1,
    RoomClaudeRequestV1,
    RoomClaudeUtteranceV1,
)

from .claude_session import ClaudeTurnResult, run_room_turn
from .room_prompt import (
    append_system_prompt_for,
    build_turn_prompt,
    filtered_summary,
    is_pass,
    line_key,
    lines_after_mark,
    newest_created_at,
)
from .room_tools import TurnTools, footer_for, prepare_turn_tools, with_footer
from .session_store import forget_session, peek_or_mint_session, remember_session
from .settings import Settings, get_settings

logger = logging.getLogger("orion-room-companion")


def setup_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("[ROOM_COMPANION] %(asctime)s %(levelname)s - %(name)s - %(message)s")
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(handler)


def build_heartbeat_chassis(settings: Settings) -> HeartbeatOnly:
    return HeartbeatOnly(
        ChassisConfig(
            service_name=settings.SERVICE_NAME,
            service_version=settings.SERVICE_VERSION,
            node_name=settings.ROOM_COMPANION_NODE_NAME,
            bus_url=settings.ORION_BUS_URL,
            bus_enabled=settings.ORION_BUS_ENABLED,
            heartbeat_interval_sec=settings.HEARTBEAT_INTERVAL_SEC,
        )
    )


# Env the subprocess is allowed to inherit. An ALLOWLIST, not a denylist:
# a denylist has to enumerate every way Claude Code can be redirected to a
# different provider or credential, and the first draft of this function
# already missed CLAUDE_CODE_OAUTH_TOKEN -- which is exactly the variable
# that, if it arrived from ambient os.environ rather than deliberately, would
# authenticate as someone else's credential entirely -- plus the
# Bedrock/Vertex switches and ANTHROPIC_MODEL. Anything genuinely needed gets
# added here deliberately; nothing arrives by accident. As of 2026-08-18 the
# ONE deliberate exception is CLAUDE_CODE_OAUTH_TOKEN itself: build_subprocess_env
# injects it explicitly from settings.ROOM_COMPANION_CLAUDE_OAUTH_TOKEN below,
# the same way it already does for CLAUDE_CONFIG_DIR -- never through this
# allowlist, so _ENV_DENY_PREFIXES still blocks any *ambient* CLAUDE_CODE_OAUTH_TOKEN
# that isn't the one this service was deliberately configured with.
_ENV_ALLOWLIST = frozenset(
    {
        "PATH", "HOME", "LANG", "LC_ALL", "TZ", "TERM",
        "HOSTNAME", "PWD", "SHELL", "USER", "LOGNAME",
        "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
        # Claude Code's own root-sandbox gate; without it the CLI refuses to
        # start under bypassPermissions as root. See
        # orion/fcc/claude_spawn.py::claude_permission_argv.
        "IS_SANDBOX", "CLAUDE_CODE_BUBBLEWRAP",
    }
)

# Names that must never reach the subprocess even if someone adds them to the
# allowlist by mistake. Belt to the allowlist's braces, and the thing the
# credential-isolation tests assert on directly.
_ENV_DENY_PREFIXES = ("ANTHROPIC_", "CLAUDE_CODE_OAUTH", "AWS_", "GOOGLE_", "GCP_")


def build_subprocess_env(settings: Settings, *, tools: bool = False) -> Dict[str, str]:
    """Env for the `claude` subprocess, built from an allowlist.

    This is the load-bearing part, not hygiene. orion-hub's FCC lane sets
    ANTHROPIC_BASE_URL to a local gateway and ANTHROPIC_AUTH_TOKEN alongside
    it (orion/harness/fcc_motor.py; the Hub's own bridge was removed 2026-12-03), which turns `claude`
    into a harness driving LOCAL models. If either reached this subprocess the
    room would still produce fluent text -- it just would not be Claude, which
    is the hardest failure here to notice by eye. ANTHROPIC_API_KEY would open
    a second pay-per-token billing relationship instead of reusing the
    operator's subscription. An *ambient* CLAUDE_CODE_OAUTH_TOKEN (leaked from
    the host shell, a copy-paste mistake) would authenticate as someone else's
    credential entirely -- which is why it is still on _ENV_DENY_PREFIXES and
    never read out of os.environ here.

    The real, deliberately-configured token is injected below from
    settings.ROOM_COMPANION_CLAUDE_OAUTH_TOKEN -- the same explicit-injection
    pattern already used for CLAUDE_CONFIG_DIR, not the ambient allowlist path.
    """
    env = {k: v for k, v in os.environ.items() if k in _ENV_ALLOWLIST}
    env = {
        k: v for k, v in env.items()
        if not any(k.startswith(prefix) for prefix in _ENV_DENY_PREFIXES)
    }
    env["CLAUDE_CONFIG_DIR"] = settings.ROOM_COMPANION_CLAUDE_CONFIG_DIR
    if settings.ROOM_COMPANION_CLAUDE_OAUTH_TOKEN:
        env["CLAUDE_CODE_OAUTH_TOKEN"] = settings.ROOM_COMPANION_CLAUDE_OAUTH_TOKEN.get_secret_value()
    if tools:
        # A consent ask may take 40 s; the CLI must not give up on the MCP call before the broker answers.
        env["MCP_TOOL_TIMEOUT"] = str(int(settings.ROOM_COMPANION_TOOLS_MCP_TIMEOUT_MS))
    return env


def room_key(request: RoomClaudeRequestV1) -> str:
    return f"{request.platform}:{request.room_id}"


def ensure_runtime_dirs(settings: Settings) -> None:
    """Create the workspace before spawning into it.

    Cannot be done in the Dockerfile: the workspace lives under /data, which
    is a volume mount, so any image-time mkdir is masked at runtime. Caught by
    the live smoke, which failed every turn with
    `FileNotFoundError: '/data/workspace'` -- subprocess cwd is resolved by
    the OS, so a missing dir kills the turn before `claude` ever starts.

    Called per turn rather than only at startup so the smoke (which drives
    run_turn directly, without the consumer loop) works the same way.
    """
    Path(settings.ROOM_COMPANION_WORKSPACE).mkdir(parents=True, exist_ok=True)


def run_turn(settings: Settings, request: RoomClaudeRequestV1) -> RoomClaudeUtteranceV1:
    """One Claude turn, always producing an utterance -- including on failure.

    A failed turn publishes ok=False with the error text rather than staying
    silent. A room whose token expired must say so out loud; a silent skip is
    indistinguishable from Claude choosing not to speak, which is exactly the
    confusion that makes an outage invisible.
    """
    ensure_runtime_dirs(settings)
    key = room_key(request)
    # A consult room (Hub's consult loop, orion.consult.core): Hub writes the whole user-role
    # text itself, Claude reads the code read-only, thinks harder and gets more time.
    consult = consult_id_from_room(request.room_id) is not None
    slot = peek_or_mint_session(
        settings.ROOM_COMPANION_SESSION_STATE_PATH, key, rotate_daily=not consult
    )
    session_id, resume = slot.session_id, slot.resume

    # A resumed session gets only the lines it has not been sent: Hub sends the
    # whole window on every invite and does not know this session's mark.
    transcript = request.transcript if not resume else lines_after_mark(
        request.transcript,
        sent_up_to=slot.sent_up_to,
        claude_participant_id=settings.ROOM_COMPANION_PARTICIPANT_ID,
        sent_keys=slot.sent_keys,
    )
    prompt = request.prompt if consult else build_turn_prompt(
        prompt=request.prompt,
        invited_by_name=request.invited_by,
        transcript=transcript,
        # filtered_summary(), not the raw dict. This is the privacy boundary:
        # the summary is third-party-bound, so it goes through the allowlist
        # rather than whatever orion-social-memory happens to include today.
        social_memory_summary=filtered_summary(request.social_memory_summary),
        first_turn=not resume,
        hub_index=request.hub_index,
        transcript_note=request.transcript_note,
    )
    # Orion's tools (Patch 1b): room turns only, never a consult. A failure to prepare them runs the turn
    # without tools (the old `--tools ""` argv), never with anything wider.
    turn_tools: Optional[TurnTools] = None
    if settings.ROOM_COMPANION_TOOLS_ENABLED and not consult:
        try:
            turn_tools = prepare_turn_tools(settings, request, claude_session_id=session_id)
        except Exception:
            logger.warning("room_companion_tools_prepare_failed request=%s -- turn runs without tools",
                           request.request_id, exc_info=True)
    logger.info(
        "room_companion_prompt room=%s request=%s resume=%s minted=%s lines=%d/%d prompt_chars=%d tools=%s",
        key, request.request_id, resume, slot.minted_reason or "-",
        len(transcript), len(request.transcript), len(prompt), turn_tools is not None,
    )

    footer: Optional[str] = None
    try:
        result = run_room_turn(
            prompt,
            claude_bin=settings.ROOM_COMPANION_CLAUDE_BIN,
            model=settings.ROOM_COMPANION_CONSULT_MODEL if consult else settings.ROOM_COMPANION_MODEL,
            effort=settings.ROOM_COMPANION_CONSULT_EFFORT if consult else settings.ROOM_COMPANION_EFFORT,
            setting_sources_env_key=settings.ROOM_COMPANION_SETTING_SOURCES_ENV_KEY,
            session_id=session_id,
            resume=resume,
            # A turn with Orion's tools may wait on up to 3 consent asks (40 s each) and 6 reads (15 s each).
            timeout_sec=(settings.ROOM_COMPANION_CONSULT_TIMEOUT_SEC if consult
                         else settings.ROOM_COMPANION_TOOLS_TURN_TIMEOUT_SEC if turn_tools is not None
                         else settings.ROOM_COMPANION_TIMEOUT_SEC),
            # EVERY turn, not just the first. An earlier version passed this only
            # when minting a session, on the assumption that `--resume` carried the
            # framing forward. It does not: verified live in this container with a
            # marker instruction, a resumed turn WITHOUT the flag reverted to
            # Claude Code's default CLI persona ("Goodbye! Let me know if you need
            # anything else.") -- the assistant-taking-orders voice this room is
            # explicitly not for. Re-passing it on resume restores the framing,
            # 3/3 runs.
            #
            # Do NOT "fix" this by moving the framing into the user-role text
            # instead: that was tried and Claude correctly refused it as a
            # prompt-injection pattern ("it's embedded in a user-turn message
            # formatted to look like a system directive"). System framing has to
            # arrive as system framing.
            # Auto-invites additionally get permission to stay quiet. A manual
            # invite is someone actually asking, so passing there would be rude.
            append_system_prompt=append_system_prompt_for(
                trigger=request.trigger,
                prompt=request.prompt,
                consult=consult,
                tools=turn_tools is not None,
            ),
            env=build_subprocess_env(settings, tools=turn_tools is not None),
            cwd=settings.ROOM_COMPANION_CONSULT_REPO if consult else settings.ROOM_COMPANION_WORKSPACE,
            tools=settings.ROOM_COMPANION_CONSULT_TOOLS if consult else "",
            consult=consult,
            mcp_config_path=turn_tools.mcp_config_path if turn_tools is not None else None,
        )
    finally:
        # The per-turn files hold the invite text: removed even when the turn raises.
        if turn_tools is not None:
            footer = footer_for(turn_tools.call_log_path)
            turn_tools.cleanup()

    # A resume against a session the CLI no longer holds fails identically on
    # every retry, so the room would be wedged forever. Drop the mapping and
    # let the next turn mint a fresh session, reseeded from the transcript.
    if not result.ok and resume and _looks_like_missing_session(result.error):
        logger.warning("room_companion_session_lost room=%s session=%s -- forgetting", key, session_id)
        forget_session(settings.ROOM_COMPANION_SESSION_STATE_PATH, key)
    elif result.ok:
        # Persist only after the turn that creates the session actually
        # succeeds. Writing at mint time meant a failed first turn left the map
        # pointing at a session the CLI never created, so the NEXT turn had to
        # burn a doomed --resume before self-healing.
        #
        # Record what the CLI reported rather than what was asked for: today
        # --session-id is honored exactly, but nothing would notice if that
        # changed, and a drifted map resumes the wrong conversation.
        remember_session(
            settings.ROOM_COMPANION_SESSION_STATE_PATH,
            key,
            result.claude_session_id or session_id,
            day=slot.day,
            # Every line Hub sent is now held by this session: the ones just
            # sent, and the older ones it already had.
            sent_up_to=newest_created_at(request.transcript),
            sent_keys=[k for k in (line_key(e) for e in request.transcript) if k],
        )

    utterance = _to_utterance(settings, request, result)
    if footer:
        logger.info("room_companion_tools_footer request=%s footer=%s", request.request_id, footer[:400])
        if utterance.ok and not utterance.passed:
            # Server-side text, so Juniper sees every lookup without any change to Hub's page.
            utterance = utterance.model_copy(update={"text": with_footer(utterance.text, footer)})
    return utterance


def _looks_like_missing_session(error: Optional[str]) -> bool:
    if not error:
        return False
    lowered = error.lower()
    # Parenthesised for readability; `and` already binds tighter than `or`,
    # so this was never a precedence bug -- but the second clause is broad
    # enough to matter, so it should be obvious what it means.
    return ("no conversation found" in lowered) or ("session" in lowered and "not found" in lowered)


def _to_utterance(
    settings: Settings, request: RoomClaudeRequestV1, result: ClaudeTurnResult
) -> RoomClaudeUtteranceV1:
    # A pass is a real, successful, BILLED turn in which Claude chose silence.
    # It keeps ok=True and its true cost_usd -- suppressing the event would
    # hide that spend from the meter, and deciding not to speak costs the same
    # tokens as speaking.
    passed = bool(result.ok and is_pass(result.text) and consult_id_from_room(request.room_id) is None)
    return RoomClaudeUtteranceV1(
        request_id=request.request_id,
        correlation_id=request.correlation_id,
        platform=request.platform,
        room_id=request.room_id,
        session_id=request.session_id,
        responder=ExternalRoomResponderV1(
            participant_id=settings.ROOM_COMPANION_PARTICIPANT_ID,
            participant_name=settings.ROOM_COMPANION_PARTICIPANT_NAME,
            participant_kind="peer_ai",
        ),
        text="" if passed else result.text,
        passed=passed,
        claude_session_id=result.claude_session_id,
        model=result.model,
        cost_usd=result.cost_usd,
        duration_ms=result.duration_ms,
        ok=result.ok,
        error=result.error,
    )


async def publish_utterance(
    settings: Settings, bus: OrionBusAsync, utterance: RoomClaudeUtteranceV1
) -> None:
    if bus is None or not getattr(bus, "enabled", False):
        return
    envelope = BaseEnvelope(
        kind="room.claude.utterance.v1",
        source=ServiceRef(
            name=settings.SERVICE_NAME,
            version=settings.SERVICE_VERSION,
            node=settings.ROOM_COMPANION_NODE_NAME,
        ),
        payload=utterance.model_dump(mode="json"),
    )
    await bus.publish(settings.CHANNEL_ROOM_CLAUDE_UTTERANCE, envelope)


def parse_request(raw: Any) -> Optional[RoomClaudeRequestV1]:
    """Accept either a bare payload or a BaseEnvelope-wrapped one."""
    if not isinstance(raw, dict):
        return None
    payload = raw.get("payload") if isinstance(raw.get("payload"), dict) else raw
    try:
        return RoomClaudeRequestV1.model_validate(payload)
    except Exception:
        logger.exception("room_companion_bad_request_payload")
        return None


async def handle_message(settings: Settings, bus: OrionBusAsync, raw: Any) -> None:
    request = parse_request(raw)
    if request is None:
        return
    logger.info(
        "room_companion_turn_start room=%s request=%s invited_by=%s",
        request.room_id, request.request_id, request.invited_by,
    )
    # Blocking subprocess work off the event loop so the heartbeat keeps
    # beating and a slow turn does not stall the consumer.
    try:
        utterance = await asyncio.to_thread(run_turn, settings, request)
    except Exception as exc:
        # An unexpected crash must still be audible. Without this, the
        # consumer's blanket handler logs and drops the request, and the room
        # sees silence -- indistinguishable from Claude choosing not to speak,
        # which is exactly what makes an outage invisible.
        logger.exception("room_companion_turn_crashed request=%s", request.request_id)
        utterance = _to_utterance(
            settings,
            request,
            ClaudeTurnResult(
                ok=False, text="", claude_session_id=None, model=None,
                cost_usd=0.0, duration_ms=0, exit_code=-1,
                error=f"room companion crashed: {type(exc).__name__}: {exc}"[:2000],
            ),
        )
    logger.info(
        "room_companion_turn_done room=%s request=%s ok=%s passed=%s model=%s cost_usd=%.6f ms=%d chars=%d%s",
        request.room_id, request.request_id, utterance.ok, utterance.passed, utterance.model,
        utterance.cost_usd, utterance.duration_ms, len(utterance.text),
        f" error={utterance.error}" if utterance.error else "",
    )
    await publish_utterance(settings, bus, utterance)


async def run_consumer(settings: Settings, bus: OrionBusAsync, stop: asyncio.Event) -> None:
    async def _handle(msg: dict) -> None:
        try:
            data = msg.get("data")
            raw = json.loads(data if isinstance(data, str) else data.decode("utf-8"))
        except Exception:
            logger.exception("room_companion_bad_envelope")
            return
        try:
            await handle_message(settings, bus, raw)
        except Exception:
            # One bad turn must not kill the consumer loop.
            logger.exception("room_companion_handle_failed")

    await run_subscription(
        bus,
        settings.CHANNEL_ROOM_CLAUDE_REQUEST,
        _handle,
        stop_event=stop,
        name="room-companion-claude-request",
    )


async def main_async() -> None:
    setup_logging()
    settings = get_settings()
    stop = asyncio.Event()

    def _handle_signal() -> None:
        stop.set()

    loop = asyncio.get_running_loop()
    import signal

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _handle_signal)
        except NotImplementedError:
            pass

    heartbeat = build_heartbeat_chassis(settings)
    if settings.ORION_BUS_ENABLED:
        await heartbeat.start_background()

    bus = OrionBusAsync(
        settings.ORION_BUS_URL,
        enabled=settings.ORION_BUS_ENABLED,
        enforce_catalog=settings.ORION_BUS_ENFORCE_CATALOG,
    )
    try:
        if settings.ORION_BUS_ENABLED:
            await bus.connect()
            logger.info(
                "room_companion_listening channel=%s participant=%s model=%s",
                settings.CHANNEL_ROOM_CLAUDE_REQUEST,
                settings.ROOM_COMPANION_PARTICIPANT_NAME,
                settings.ROOM_COMPANION_MODEL,
            )
            await run_consumer(settings, bus, stop)
        else:
            logger.warning("orion_bus_disabled_idle")
            await stop.wait()
    finally:
        if settings.ORION_BUS_ENABLED:
            await heartbeat.stop()


def main() -> None:
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
