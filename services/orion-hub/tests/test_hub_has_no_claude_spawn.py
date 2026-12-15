"""The Hub never spawns `claude`; "@claude" still goes to the room companion.

Juniper, 2026-12-03 (issue #4407): remove agent-claude mode, kill means kill. It spawned
`claude` inside the Hub, in Orion's sandbox, next to the Hub's Docker socket. She uses
"@claude" instead: app.js posts it to /api/room/claude/invite, the route hands it to
scripts/room_claude_relay.py, and the relay puts it on the bus for orion-room-companion,
which holds the Claude credential. These checks fail if a Hub claude spawn comes back or the
@claude path breaks.
"""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path

os.environ.setdefault("CHANNEL_VOICE_TRANSCRIPT", "orion:voice:transcript")
os.environ.setdefault("CHANNEL_VOICE_LLM", "orion:voice:llm")
os.environ.setdefault("CHANNEL_VOICE_TTS", "orion:voice:tts")
os.environ.setdefault("CHANNEL_COLLAPSE_INTAKE", "orion:collapse:intake")
os.environ.setdefault("CHANNEL_COLLAPSE_TRIAGE", "orion:collapse:triage")

HUB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
# The Hub process runs its own scripts/ and app/, and orion/hub/ (turn orchestration).
HUB_PY = [p for d in (HUB_ROOT / "scripts", HUB_ROOT / "app", REPO_ROOT / "orion" / "hub") for p in d.rglob("*.py")
          if "/tests/" not in p.as_posix()]
# The list form, same shape as orion/fcc/tests/test_claude_spawn_sites_inventory.py's SPAWN pattern ...
SPAWN = re.compile(r'\[\s*(?:claude_bin|claude_path|self\.claude_bin|"claude"|\'claude\')\s*,\s*"(?:-p|--print)"')
# ... and the call form: create_subprocess_exec("claude", ...), subprocess.run(["claude" ...]), which("claude").
SPAWN_CALL = re.compile(r'(?:create_subprocess_exec|create_subprocess_shell|Popen|subprocess\.\w+|which)\(\s*\[?\s*[\'"]claude[\'" ]')
SPAWN_HELPERS = ("orion.fcc.claude_spawn", "claude_permission_argv", "fcc_claude_bridge", "run_turn_from_settings")


def test_no_hub_module_spawns_claude() -> None:
    offenders = []
    for p in HUB_PY:
        text = p.read_text(encoding="utf-8")
        if SPAWN.search(text) or SPAWN_CALL.search(text) or any(h in text for h in SPAWN_HELPERS):
            offenders.append(str(p.relative_to(REPO_ROOT)))
    assert offenders == [], f"Hub code spawns claude again: {offenders}"


def test_hub_import_closure_reaches_no_claude_spawn(monkeypatch) -> None:
    """The Hub holds the Docker socket, so nothing it imports may start claude (issue #4407, Swing C).

    Uses the host-reach gate's own walker (scripts/check_host_reach.py rule 3): the Hub's .py files
    plus every orion/ module they import, import by import. It used to reach fcc_motor.py through
    runtime_activity.py and turn_orchestrator.py -> runner.py.
    """
    monkeypatch.syspath_prepend(str(REPO_ROOT / "scripts"))
    from check_host_reach import SpawnFinder

    assert SpawnFinder(REPO_ROOT).service("services/orion-hub") == []


# Modules that start claude. The walker above reads literal "import orion..." lines only, and its spawn detector is
# textual (a subprocess call whose argv names claude in the same file). A dynamic import, or a helper that reads the
# binary from config, is invisible to it. This runtime check (Orion's review, PR #4774) imports the Hub app for real.
SPAWN_MODULES = ("orion.harness.fcc_motor", "orion.harness.fcc_warm_pool", "orion.harness.runner")


def test_importing_the_hub_app_loads_no_claude_starting_module() -> None:
    """A fresh interpreter imports the Hub's ASGI app and the turn orchestrator, then lists what got loaded.

    On origin/main before this change it loaded orion.harness.fcc_motor and orion.harness.runner.
    """
    import subprocess
    import sys

    code = ("import sys, scripts.main, orion.hub.turn_orchestrator; "
            f"print(sorted(m for m in sys.modules if m in {SPAWN_MODULES!r}))")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(HUB_ROOT), str(REPO_ROOT)])}
    proc = subprocess.run([sys.executable, "-c", code], cwd=HUB_ROOT, env=env, capture_output=True, text=True,
                          timeout=180, check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip().splitlines()[-1] == "[]"


def test_agent_claude_modules_and_keys_are_gone() -> None:
    for rel in ("scripts/fcc_claude_bridge.py", "scripts/agent_claude_input.py", "scripts/fcc_env_catalog.py",
                "scripts/fcc_mcp_config.py"):
        assert not (HUB_ROOT / rel).exists(), rel
    from app.settings import Settings

    assert [k for k in Settings.model_fields if k.startswith(("HUB_AGENT_CLAUDE_", "HUB_FCC_"))] == []
    for rel in (".env_example", "docker-compose.yml"):
        text = (HUB_ROOT / rel).read_text(encoding="utf-8")
        assert "HUB_AGENT_CLAUDE_" not in text, rel
        assert "HUB_FCC_" not in text, rel
    compose = (HUB_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "/usr/local/bin/claude" not in compose, "the claude binary is mounted into the Hub again"
    assert ":/root/.fcc" not in compose, "the operator's ~/.fcc secrets are mounted into the Hub again"
    assert "IS_SANDBOX" not in (HUB_ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_ui_sends_no_agent_claude_mode() -> None:
    app_js = (HUB_ROOT / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "agent-claude" not in app_js
    assert "applyAgentClaudePayloadFields" not in app_js


def test_at_claude_goes_from_the_chat_box_to_the_room_relay() -> None:
    app_js = (HUB_ROOT / "static" / "js" / "app.js").read_text(encoding="utf-8")
    ask = app_js[app_js.index("async function askClaude(") :]
    assert "/api/room/claude/invite" in ask[:4000]
    routes = (HUB_ROOT / "scripts" / "api_routes.py").read_text(encoding="utf-8")
    route = routes[routes.index('@router.post("/api/room/claude/invite")') :]
    assert "room_claude_relay.invite(" in route[:4000]
    relay = (HUB_ROOT / "scripts" / "room_claude_relay.py").read_text(encoding="utf-8")
    assert "await self._publish(self.request_channel" in relay
    main = (HUB_ROOT / "scripts" / "main.py").read_text(encoding="utf-8")
    assert "CHANNEL_ROOM_CLAUDE_REQUEST" in main[main.index("RoomClaudeRelay(") :][:1500]


def test_invite_route_hands_the_prompt_to_the_relay(monkeypatch) -> None:
    import scripts.api_routes as routes
    import scripts.main as hub_main
    from orion.schemas.room_claude import RoomClaudeRequestV1
    from scripts.settings import settings

    class _Relay:
        enabled = True
        kw: dict = {}

        async def invite(self, **kw):
            self.kw = kw
            return RoomClaudeRequestV1(
                room_id=kw["room_id"], invited_by=kw["invited_by"], prompt=kw["prompt"], transcript=kw["transcript"]
            )

    async def _no_transcript(session_id, limit):
        return []

    relay = _Relay()
    monkeypatch.setattr(hub_main, "room_claude_relay", relay, raising=False)
    monkeypatch.setattr(settings, "HUB_ROOM_CLAUDE_CONTEXT_MODE", "recent", raising=False)
    monkeypatch.setattr(routes, "_recent_room_transcript", _no_transcript)
    out = asyncio.run(routes.api_room_claude_invite(routes.RoomClaudeInviteRequest(prompt="why?", session_id="s")))
    assert out["ok"] is True
    assert relay.kw["prompt"] == "why?"
