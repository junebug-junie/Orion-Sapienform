"""PreToolUse hook for a self-report FCC turn.

Installed only when the runner applies self-report tool scope: a Juniper
chat reply, relational stance, ``needs_self_model_check``, and not a
session round-up. Bash is allowed when ``self_report_bash_allowed`` says
the whole line is strict self-model psql, or the line is one
``python -P -m orion.dig``. That checker is fail-closed. It is not the Epic
0b receipt lex. Every other tool is allowed only when it is Bash's
companions on the same list: ToolSearch, a path-limited Read, and every
introspect tool except the two that write to Orion's record.

``bypassPermissions`` does not skip this hook. Exit 2 is the refusal the
model sees. A turn that is not self-report never installs the hook, so
today's toolset is unchanged.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Run by file path from the claude subprocess (python .../self_report_tool_hook.py).
# Put the repo root on sys.path before importing orion, same as mesh_edge_hook.
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from orion.dig.invocation import command_position, dig_invocation, shell_tokens  # noqa: E402
from orion.harness.reading_receipts import SELF_REPORT_INTROSPECT_TOOLS  # noqa: E402
from orion.harness.self_report_bash import self_report_bash_allowed  # noqa: E402

_PYTHON_WORD = re.compile(r"(?:.*/)?python(?:\d+(?:\.\d+)*)?")

# Set on the claude subprocess for the turn. The hook does not read it:
# installation is the gate. The env is the trace that this process is scoped.
SELF_REPORT_SCOPE_ENV = "ORION_FCC_SELF_REPORT_TOOL_SCOPE"
BLOCK_MARKER = "Self-report tool scope"

# Built-ins the self-report allowlist keeps besides the introspect set.
_SELF_REPORT_BARE_TOOLS = ("Bash", "Read", "ToolSearch")

# Default dig home and the only subdirectories Read may open on a self-report
# turn: cut dig JSON/docs, copied `dig look` frames, and copied `dig paint`
# pictures. `$ORION_DIG_HOME/repo`, `past`, `projects`, and `self` stay closed.
DEFAULT_DIG_HOME = Path("/mnt/orion-fcc")
DIG_READ_SUBDIRS = ("dig", "look", "paint")
# Pictures staged for a turn: one the daydream_pictures tool opened, or one Juniper sent with
# her message. Only the running turn's own folder opens. Hub names it by the turn's id, and a
# folder that an earlier turn left behind stays shut (Orion's review of PR #5847).
ATTACHMENTS_SUBDIR = "attachments"
TURN_ID_ENV = "ORION_TURN_CORRELATION_ID"  # = fcc_motor.TURN_CORRELATION_ENV
# An id that attachment_staging.staging_dir_for uses unchanged as the folder name.
_TURN_FOLDER = re.compile(r"(?!\.+\Z)[A-Za-z0-9_.-]{1,64}")


def self_report_read_allowed(file_path: Any, *, dig_home: Optional[Path] = None) -> bool:
    """True only when ``file_path`` resolves inside ``<dig_home>/{dig,look,paint}/``
    or this turn's own ``<dig_home>/attachments/<turn id>/``.

    Fail closed on non-strings, empty or NUL paths, relative paths, ``..``
    escapes, symlink escapes, sibling-prefix traps, and the root folders
    themselves. Keeps repo files (including ``$ORION_DIG_HOME/repo`` and
    ``past``) closed while letting a self-report turn open cut dig results
    (issue #5503), copied camera frames (issue #5498), and copied paintings.
    """
    if not isinstance(file_path, str):
        return False
    text = file_path.strip()
    if not text or "\x00" in text:
        return False
    raw = Path(text)
    if not raw.is_absolute():
        return False
    base = dig_home if dig_home is not None else Path(os.environ.get("ORION_DIG_HOME") or str(DEFAULT_DIG_HOME))
    try:
        base_resolved = base.resolve(strict=False)
        target = raw.resolve(strict=False)
    except OSError:
        return False
    roots = [base_resolved / subdir for subdir in DIG_READ_SUBDIRS]
    turn_id = os.environ.get(TURN_ID_ENV) or ""
    if _TURN_FOLDER.fullmatch(turn_id):
        roots.append(base_resolved / ATTACHMENTS_SUBDIR / turn_id)
    for root in roots:
        if target != root and target.is_relative_to(root):
            return not target.is_dir()
    return False


def self_report_allowed_tools() -> List[str]:
    """``--allowedTools`` for a self-report turn, in a stable order.

    Bash is hook-narrowed. ToolSearch is how Claude Code loads a deferred
    introspect tool. Every introspect tool is open except
    ``record_correction`` / ``queue_curiosity_focus`` (Orion PR #4533 r3).
    Epic 0b receipts still classify those write tools on non-scoped turns.
    """
    return [*_SELF_REPORT_BARE_TOOLS, *sorted(SELF_REPORT_INTROSPECT_TOOLS)]


def apply_self_report_tool_scope(argv: List[str], mcp_config_path: Path) -> None:
    """Attach MCP, but pre-approve only the self-report allowlist.

    The config may still list firecrawl. Those servers are not in
    ``--allowedTools``. The hook refuses them if the model calls one anyway.
    """
    from orion.fcc.claude_spawn import extend_mcp_argv

    extend_mcp_argv(argv, mcp_config_path, allowed_tools=self_report_allowed_tools())


def _refuse(reason: str) -> str:
    return (
        f"{BLOCK_MARKER}: Blocked: {reason} "
        "This turn can run python -P -m orion.dig, open dig output files "
        "under $ORION_DIG_HOME/dig, look, or paint, or a picture in this turn's "
        "own attachments folder, with Read, or check "
        "self_concept_history and self_sense_eval_log with psql and "
        "$ORION_CURIOSITY_PG_DSN, or an allowlisted introspect tool. "
        "Repo search, repo Read, the GitHub tool, and firecrawl stay closed. "
        "dig history and dig open still reach GitHub and the repo "
        "through the kit."
    )


def _combined_pm_dig(command: str) -> bool:
    """True when a python command word runs combined ``-Pm orion.dig``.

    ``dig_invocation`` misses that combined flag. A substring would also
    match ``echo -Pm orion.dig``, so this asks the tokens.
    """
    tokens = shell_tokens(command)
    if not tokens:
        return False
    for i, tok in enumerate(tokens):
        if not command_position(tokens, i) or _PYTHON_WORD.fullmatch(tok) is None:
            continue
        j = i + 1
        saw_pm = False
        while j < len(tokens) and tokens[j].startswith("-") and tokens[j] != "-m":
            if tokens[j] == "-Pm":
                saw_pm = True
            j += 2 if tokens[j] in ("-X", "-W") else 1
        if saw_pm and j < len(tokens) and tokens[j] == "orion.dig":
            return True
    return False


def _looks_like_dig_line(command: str) -> bool:
    """True when the refused Bash line was trying to invoke the dig kit.

    ``dig_invocation`` already knows a real command from quoted prose, so
    ``echo -m orion.dig`` and ``rg -m orion.dig`` stay closed-tool refusals.
    Combined ``-Pm orion.dig`` is a documented miss of that detector, and
    the hook still names it as a shape miss when python is the command.
    """
    text = command.strip()
    return dig_invocation(text) is not None or _combined_pm_dig(text)


def decide(payload: Dict[str, Any]) -> Optional[str]:
    """Block message for this PreToolUse payload, or None to allow."""
    name = str(payload.get("tool_name") or "")
    if not name:
        return _refuse("the call did not name a tool.")
    if name == "Bash":
        tool_input = payload.get("tool_input") or {}
        command = tool_input.get("command") if isinstance(tool_input, dict) else ""
        command_text = command if isinstance(command, str) else ""
        if self_report_bash_allowed(command_text):
            return None
        if _looks_like_dig_line(command_text):
            return _refuse(
                "this Bash line is not one python -P -m orion.dig. "
                "A missing -P, a $ the shell would expand, a second "
                "command, or extra shell on the line is a shape miss. "
                "Retry as one dig. A shape miss is not a closed record."
            )
        return _refuse(
            "Bash on this turn may only run python -P -m orion.dig, "
            "or psql against $ORION_CURIOSITY_PG_DSN."
        )
    if name == "Read":
        tool_input = payload.get("tool_input") or {}
        file_path = tool_input.get("file_path") if isinstance(tool_input, dict) else None
        if self_report_read_allowed(file_path):
            return None
        shown = repr(file_path)[:120] if file_path is not None else "missing"
        return _refuse(
            "Read on this turn may only open files under "
            f"$ORION_DIG_HOME/dig, look, or paint, or this turn's own attachments folder (got {shown})."
        )
    if name in self_report_allowed_tools():
        return None
    return _refuse(f"{name} is not on the self-report allowlist.")


def hook_entry(python_bin: str) -> Dict[str, Any]:
    """The PreToolUse entry for ``--settings``. Matcher ``*`` so firecrawl is judged too."""
    parts = [python_bin, str(Path(__file__).resolve())]
    cmd = " ".join(shlex.quote(p) for p in parts)
    return {"matcher": "*", "hooks": [{"type": "command", "command": cmd}]}


def main(argv: Optional[List[str]] = None) -> int:
    del argv
    try:
        payload = json.load(sys.stdin)
    except Exception:  # noqa: BLE001 -- unreadable stdin is a refusal, not a pass
        sys.stderr.write(_refuse("the hook could not read its input.") + "\n")
        return 2
    if not isinstance(payload, dict):
        sys.stderr.write(_refuse("the hook input was not a tool call.") + "\n")
        return 2
    try:
        message = decide(payload)
    except Exception as exc:  # noqa: BLE001 -- a check we could not finish holds the call
        message = _refuse(f"the self-report check failed ({type(exc).__name__}).")
    if message is None:
        return 0
    sys.stderr.write(message + "\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
