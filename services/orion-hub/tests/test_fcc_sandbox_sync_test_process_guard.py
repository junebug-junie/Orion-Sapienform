"""The Hub runs no git in Orion's FCC sandbox (issue #4358, spec 2026-12-03 A1).

Orion is root in the harness governor and can write the sandbox's ``.git/config``
(``core.fsmonitor``, ``core.hooksPath``, a filter driver). Any git command the Hub ran there
would run Orion's command next to the Hub's real Docker socket and host network. The sync moved
into the governor (services/orion-harness-governor/app/sandbox_sync_loop.py); the Hub mounts the
sandbox read-only. (This file used to hold the 2026-08-14 test-process guard for the Hub's
connect-time sync; that sync is gone, so a test process can no longer reach it either.)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
HUB_ROOT = Path(__file__).resolve().parents[1]
for candidate in (REPO_ROOT, HUB_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

os.environ.setdefault("CHANNEL_VOICE_TRANSCRIPT", "orion:voice:transcript")
os.environ.setdefault("CHANNEL_VOICE_LLM", "orion:voice:llm")
os.environ.setdefault("CHANNEL_VOICE_TTS", "orion:voice:tts")
os.environ.setdefault("CHANNEL_COLLAPSE_INTAKE", "orion:collapse:intake")
os.environ.setdefault("CHANNEL_COLLAPSE_TRIAGE", "orion:collapse:triage")

HUB_CODE = [p for p in (HUB_ROOT / "scripts").rglob("*.py")] + [p for p in (HUB_ROOT / "app").rglob("*.py")]


def test_hub_code_never_calls_the_sandbox_sync() -> None:
    offenders = [str(p.relative_to(HUB_ROOT)) for p in HUB_CODE
                 if "sync_fcc_sandbox" in p.read_text(encoding="utf-8")]
    assert offenders == [], f"Hub code runs the sandbox git sync again: {offenders}"


def test_hub_mounts_the_sandbox_read_only() -> None:
    compose = yaml.safe_load((HUB_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    for svc in compose["services"].values():
        for vol in svc.get("volumes") or []:
            text = vol if isinstance(vol, str) else f"{vol.get('source')}:{vol.get('target')}"
            if ":/mnt/orion-fcc" in text:
                assert text.endswith(":ro"), f"Hub sandbox mount must be :ro, got {text}"


def test_websocket_connect_starts_no_sandbox_sync() -> None:
    from scripts import websocket_handler

    assert not hasattr(websocket_handler, "_sync_fcc_sandbox_background")
    assert not hasattr(websocket_handler, "sync_fcc_sandbox")


def test_status_route_reads_the_governors_state_file(tmp_path: Path, monkeypatch) -> None:
    import json

    from scripts import api_routes

    ws = tmp_path / "repo"
    ws.mkdir()
    (tmp_path / ".fcc-sandbox-sync.json").write_text(json.dumps({"last_attempt": {"result": "synced"}}))
    monkeypatch.setattr(api_routes.settings, "HUB_AGENT_CLAUDE_WORKSPACE", str(ws))
    payload = api_routes.api_fcc_sandbox_sync()
    assert payload["synced_by"] == "orion-harness-governor"
    assert payload["state"]["last_attempt"]["result"] == "synced"


def test_agent_claude_mode_is_off_by_default() -> None:
    # It spawned claude in the sandbox inside the Hub (git on Orion's .git/config next to the socket).
    from app.settings import Settings

    assert Settings.model_fields["HUB_AGENT_CLAUDE_ENABLED"].default is False
    example = (HUB_ROOT / ".env_example").read_text(encoding="utf-8")
    assert "\nHUB_AGENT_CLAUDE_ENABLED=false\n" in example
    assert "HUB_AGENT_CLAUDE_ENABLED:-false" in (HUB_ROOT / "docker-compose.yml").read_text(encoding="utf-8")


def test_hub_code_never_runs_git_in_the_sandbox() -> None:
    # Stronger than the sync check: no Hub module may shell out to git with the sandbox as cwd
    # or -C target. (agent_claude_input used `git remote get-url` there for a GitHub brief.)
    offenders = []
    for p in HUB_CODE:
        text = p.read_text(encoding="utf-8")
        if "resolve_github_repo_coordinate" in text or "github_mcp_brief_lines" in text:
            offenders.append(str(p.relative_to(HUB_ROOT)))
    assert offenders == [], offenders


def test_planted_fsmonitor_is_never_run_by_hub_code(tmp_path: Path) -> None:
    """Acceptance check 3b, offline: a sandbox clone with a planted core.fsmonitor command. Import
    and drive every Hub entry that used to touch the sandbox; the planted command must not run."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    marker = tmp_path / "fsmonitor-ran"
    hook = tmp_path / "hook.sh"
    hook.write_text(f"#!/bin/sh\ntouch {marker}\nexit 1\n")
    hook.chmod(0o755)
    subprocess.run(["git", "-C", str(repo), "config", "core.fsmonitor", str(hook)], check=True)
    # Prove the plant works: git status in this clone does run it.
    subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True)
    assert marker.exists(), "the planted fsmonitor must fire for git status, or this test proves nothing"
    marker.unlink()

    from scripts import agent_claude_input, api_routes

    saved = api_routes.settings.HUB_AGENT_CLAUDE_WORKSPACE
    api_routes.settings.HUB_AGENT_CLAUDE_WORKSPACE = str(repo)
    os.environ["HUB_AGENT_CLAUDE_WORKSPACE"] = str(repo)
    try:
        api_routes.api_fcc_sandbox_sync()
        agent_claude_input.prepare_agent_claude_input("list PRs")
    finally:
        api_routes.settings.HUB_AGENT_CLAUDE_WORKSPACE = saved
        os.environ.pop("HUB_AGENT_CLAUDE_WORKSPACE", None)
    assert not marker.exists(), "Hub code ran git in the sandbox"
