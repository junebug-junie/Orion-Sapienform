"""Prepare Hub agent-claude turn input. v2 adds slash-command dispatch."""
from __future__ import annotations

from dataclasses import dataclass

# Operational contract for local llamacpp (~64k ctx). Not conversational stance routing.
# No GitHub MCP lines any more (spec 2026-12-03, A1): the server ran `docker run` per turn and is
# gone. Building those lines also ran `git remote get-url` in Orion's sandbox from the Hub, and the
# Hub runs no git there now (issue #4358).
AGENT_CLAUDE_OPERATOR_BRIEF = """\
Hub agent-claude runs against a local gateway with a finite context window (~64k tokens).
Before Read on any file: prefer rg/Grep with a path or pattern. For large files (e.g. orion/bus/channels.yaml), use Read offset/limit in chunks — never load whole contract YAML in one read.
For GitHub PRs, issues, and repo metadata: use the gh CLI (gh pr list, gh pr view N, gh issue view N).
"""


def _operator_brief_for_workspace(workspace: str | None = None) -> str:
    del workspace  # kept for callers; the brief no longer depends on the sandbox checkout
    return AGENT_CLAUDE_OPERATOR_BRIEF.strip()


@dataclass(frozen=True)
class TurnRequest:
    prompt: str


def prepare_agent_claude_input(text: str) -> TurnRequest:
    user_text = str(text or "").strip()
    if not user_text:
        return TurnRequest(prompt="")
    return TurnRequest(
        prompt=f"{_operator_brief_for_workspace()}\n\nOperator request:\n{user_text}"
    )
