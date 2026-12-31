"""Thin env-driven Convex HTTP client for the AI Town backend (shared lib).

Synchronous urllib on purpose (mirrors the existing MCP client). Async callers
should wrap these in ``asyncio.to_thread``.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Dict, Optional


class AitownClientError(Exception):
    def __init__(self, message: str, *, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


def _base_url() -> str:
    return str(os.environ.get("AITOWN_CONVEX_URL") or "").rstrip("/")


def _admin_key() -> str:
    return str(os.environ.get("AITOWN_ADMIN_KEY") or "").strip()


def _world_id() -> str:
    return str(os.environ.get("AITOWN_WORLD_ID") or "").strip()


def _http_timeout_sec() -> float:
    # Confirmed live 2026-07-29: under normal multi-NPC OCC contention this
    # self-hosted Convex backend's mutations routinely take 15-25s (a plain
    # `sendInput` moveTo measured at 21.6s). The old hardcoded 15s timeout
    # made every one of Orion's actuations (movement, speech injection) fail
    # client-side even though the mutation was still landing server-side a
    # few seconds later -- `processedInputNumber` kept advancing while
    # Orion's own `pathfinding`/conversation state never updated. 30s default
    # gives real headroom over the observed worst case; override per-caller
    # via env if the backend's contention profile changes.
    try:
        value = float(os.environ.get("AITOWN_HTTP_TIMEOUT_SEC") or 30.0)
    except ValueError:
        return 30.0
    # A non-positive value (e.g. "0") is a string, so `or 30.0` above doesn't
    # catch it -- treat it the same as unset/invalid rather than handing
    # urlopen an instant/negative timeout.
    return value if value > 0 else 30.0


def convex_request(endpoint: str, *, path: str, args: Optional[Dict[str, Any]] = None) -> Any:
    base = _base_url()
    key = _admin_key()
    if not base:
        raise AitownClientError("AITOWN_CONVEX_URL is not set")
    if not key:
        raise AitownClientError("AITOWN_ADMIN_KEY is not set")
    url = f"{base}/api/{endpoint.lstrip('/')}"
    payload = json.dumps({"path": path, "args": args or {}, "format": "json"}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Convex {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=_http_timeout_sec()) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise AitownClientError(f"Convex HTTP {exc.code}: {detail}", status=exc.code) from exc
    except urllib.error.URLError as exc:
        raise AitownClientError(f"Convex unreachable: {exc.reason}") from exc
    if not body.strip():
        return None
    parsed = json.loads(body)
    if isinstance(parsed, dict) and parsed.get("status") == "error":
        raise AitownClientError(str(parsed.get("errorMessage") or parsed))
    if isinstance(parsed, dict) and "value" in parsed:
        return parsed["value"]
    return parsed


def convex_query(path: str, args: Optional[Dict[str, Any]] = None) -> Any:
    return convex_request("query", path=path, args=args)


def convex_mutation(path: str, args: Optional[Dict[str, Any]] = None) -> Any:
    return convex_request("mutation", path=path, args=args)


def send_input(*, name: str, args: Dict[str, Any], world_id: Optional[str] = None) -> Any:
    wid = str(world_id or _world_id()).strip()
    if not wid:
        raise AitownClientError("AITOWN_WORLD_ID is not set")
    return convex_mutation("aiTown/main:sendInput", {"worldId": wid, "name": name, "args": args})


def heartbeat_world(world_id: Optional[str] = None) -> Any:
    """Wake/keep-alive the town engine. An `inactive` world drops all queued inputs
    (join/moveTo) until restarted, so callers that actuate must heartbeat first."""
    wid = str(world_id or _world_id()).strip()
    if not wid:
        raise AitownClientError("AITOWN_WORLD_ID is not set")
    return convex_mutation("world:heartbeatWorld", {"worldId": wid})


def resume_world() -> Any:
    """Unpause the town (``testing:resume``, the same call as Hub's Unfreeze button). Works from both
    paused states (``stoppedByDeveloper`` and the idle ``inactive``); a running town is a no-op."""
    return convex_mutation("testing:resume", {})


def stop_world() -> Any:
    """Pause the town (``testing:stop``, the same call as Hub's Freeze button): the engine stops and
    NPCs make no more LLM calls. A page heartbeat does not wake a world stopped this way; Juniper
    presses Unfreeze. An already paused town is a no-op."""
    return convex_mutation("testing:stop", {})


def set_deployment_env(name: str, value: Optional[str]) -> None:
    """Set (or, with None, remove) one Convex deployment env var. Same admin call as
    ``npx convex env set|remove`` (POST /api/update_environment_variables). Convex functions read
    the new value on their next run; no redeploy."""
    base = _base_url()
    key = _admin_key()
    if not base or not key:
        raise AitownClientError("AITOWN_CONVEX_URL / AITOWN_ADMIN_KEY is not set")
    body = json.dumps({"changes": [{"name": name, "value": value}]}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/api/update_environment_variables", data=body, method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Convex {key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=_http_timeout_sec()) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise AitownClientError(f"Convex env HTTP {exc.code}: {detail}", status=exc.code) from exc
    except urllib.error.URLError as exc:
        raise AitownClientError(f"Convex unreachable: {exc.reason}") from exc


def join_player(
    *,
    name: str,
    character: str,
    description: str,
    world_id: Optional[str] = None,
    token_identifier: Optional[str] = None,
) -> Any:
    """Spawn a named, externally-driven player (no town-AI agent) via the ``join`` input.

    Passes ``tokenIdentifier`` so Convex marks the player ``human`` (required for
    live-turn scene hooks: ``townNpcMessage`` skips when either side is human).
    Defaults the token to ``name`` when the caller omits it.
    """
    token = (token_identifier if token_identifier is not None else name).strip()
    args = {"name": name, "character": character, "description": description}
    if token:
        args["tokenIdentifier"] = token
    return send_input(name="join", args=args, world_id=world_id)


def _world_snapshot(world_id: Optional[str] = None) -> Dict[str, Any]:
    wid = str(world_id or _world_id()).strip()
    if not wid:
        raise AitownClientError("AITOWN_WORLD_ID is not set")
    ws = convex_query("world:worldState", {"worldId": wid})
    return ws if isinstance(ws, dict) else {}


def engine_running(world_id: Optional[str] = None) -> bool:
    """Whether the world's engine is processing inputs. Hub's Freeze button
    (``testing:stop``) stops it; inputs sent meanwhile queue unprocessed and the
    engine must replay them all after Unfreeze (~84k on 2026-10-28). A snapshot
    without the field reads as running."""
    engine = _world_snapshot(world_id).get("engine") or {}
    return bool(engine.get("running", True))


def _game_descriptions(world_id: Optional[str] = None) -> Dict[str, Any]:
    wid = str(world_id or _world_id()).strip()
    gd = convex_query("world:gameDescriptions", {"worldId": wid})
    return gd if isinstance(gd, dict) else {}


def list_players(world_id: Optional[str] = None) -> Any:
    """Players from ``world:worldState`` enriched with names from ``world:gameDescriptions``.

    This deployment exposes the monolithic ``world:*`` layout, not ``aiTown/world:*``.
    Returned dicts keep the raw player fields (id/position/human/...) plus ``name``.
    """
    world = _world_snapshot(world_id).get("world") or {}
    players = world.get("players") or []
    names = {
        str(d.get("playerId")): d.get("name")
        for d in (_game_descriptions(world_id).get("playerDescriptions") or [])
    }
    return [{**p, "id": str(p.get("id")), "name": names.get(str(p.get("id")))} for p in players]


def get_world_map(world_id: Optional[str] = None) -> Dict[str, Any]:
    """Static map descriptor (dimensions + object/collision layers)."""
    wm = _game_descriptions(world_id).get("worldMap")
    return wm if isinstance(wm, dict) else {}


def list_agents(world_id: Optional[str] = None) -> Any:
    world = _world_snapshot(world_id).get("world") or {}
    agents = world.get("agents") or []
    desc = {
        str(d.get("agentId")): d
        for d in (_game_descriptions(world_id).get("agentDescriptions") or [])
    }
    out = []
    for a in agents:
        aid = str(a.get("id"))
        d = desc.get(aid, {})
        out.append({**a, "id": aid, "identity": d.get("identity"), "plan": d.get("plan")})
    return out


def list_conversations(world_id: Optional[str] = None) -> Any:
    """Conversations from ``world:worldState`` (id/creator/participants[playerId,status])."""
    world = _world_snapshot(world_id).get("world") or {}
    return list(world.get("conversations") or [])


def list_messages(conversation_id: str, world_id: Optional[str] = None) -> Any:
    """Messages of a conversation (author/authorName/text)."""
    wid = str(world_id or _world_id()).strip()
    if not wid:
        raise AitownClientError("AITOWN_WORLD_ID is not set")
    msgs = convex_query("messages:listMessages", {"worldId": wid, "conversationId": conversation_id})
    return list(msgs or [])


def accept_invite(*, player_id: str, conversation_id: str, world_id: Optional[str] = None) -> Any:
    """Accept a pending conversation invite (status invited -> walkingOver)."""
    return send_input(
        name="acceptInvite",
        args={"playerId": player_id, "conversationId": conversation_id},
        world_id=world_id,
    )


def start_conversation(*, player_id: str, invitee_id: str, world_id: Optional[str] = None) -> Any:
    """Invite another player into a new conversation."""
    return send_input(
        name="startConversation",
        args={"playerId": player_id, "invitee": invitee_id},
        world_id=world_id,
    )


def leave_conversation(
    *, player_id: str, conversation_id: str, world_id: Optional[str] = None
) -> Any:
    """Leave an active conversation (mechanical; no LLM goodbye)."""
    return send_input(
        name="leaveConversation",
        args={"playerId": player_id, "conversationId": conversation_id},
        world_id=world_id,
    )


def move_to(*, player_id: str, x: float, y: float, world_id: Optional[str] = None) -> Any:
    kwargs: Dict[str, Any] = {
        "name": "moveTo",
        "args": {"playerId": player_id, "destination": {"x": float(x), "y": float(y)}},
    }
    if world_id is not None:
        kwargs["world_id"] = world_id
    return send_input(**kwargs)
