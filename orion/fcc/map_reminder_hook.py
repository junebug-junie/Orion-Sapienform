"""Post-tool reminder hook for Orion's map and ways (Door 1 & Door 2).

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (sections 3 & 4).
Runs only in allowed turn kinds (chat, pursuits, session_roundup, intention_carry,
endogenous_outreach, consult). Never prints in helpers, evals, world_pulse, field_notes,
or when ORION_WAYS_ENABLED=0 / ORION_MAP_REMINDER_ENABLED=0 / `wiki map quiet`.
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from orion.ways.record import (
    append_way_event,
    map_reminder_enabled,
)
from orion.ways.spot import (
    format_reminder_lines,
    is_hook_turn_allowed,
    is_review_turn,
    select_reminders,
)

_GH_PR_RE = re.compile(r"\bgh\s+pr\s+[a-z-]+\s+#?(\d+)\b")
_GH_ISSUE_RE = re.compile(r"\bgh\s+issue\s+[a-z-]+\s+#?(\d+)\b")
_PURSUIT_RE = re.compile(r"\b(pursuit_[0-9a-f]{12})\b")


def extract_refs_from_tool_call(tool_name: str, tool_input: Mapping[str, Any]) -> list[str]:
    """Extract exact external refs from a tool call (gh pr/issue, Read file path, pursuit id)."""
    refs: list[str] = []
    if tool_name == "Read":
        fp = str(tool_input.get("file_path") or tool_input.get("path") or "").strip()
        if fp:
            refs.append(f"file:{fp}")
            # Also match repo-relative form when inside Orion-Sapienform checkout.
            marker = "Orion-Sapienform"
            idx = fp.find(marker)
            if idx != -1:
                slash = fp.find("/", idx)
                if slash != -1 and slash + 1 < len(fp):
                    rel = f"file:{fp[slash + 1:]}"
                    if rel not in refs:
                        refs.append(rel)
        return refs

    if tool_name == "Bash":
        cmd = str(tool_input.get("command") or "")
        for n in _GH_PR_RE.findall(cmd):
            ref = f"pr:{n}"
            if ref not in refs:
                refs.append(ref)
        for n in _GH_ISSUE_RE.findall(cmd):
            ref = f"issue:{n}"
            if ref not in refs:
                refs.append(ref)
        for pid in _PURSUIT_RE.findall(cmd):
            ref = f"pursuit:{pid}"
            if ref not in refs:
                refs.append(ref)
        return refs

    return refs


def reminders_for_tool_call(
    *,
    tool_name: str,
    tool_input: Mapping[str, Any],
    workflow: str | None,
    turn_id: str,
    is_helper: bool = False,
    shapes: Iterable[str] = (),
    shown_this_turn: set[str] | None = None,
    wiki_root: Path | None = None,
    pages_by_slug: Mapping[str, dict[str, Any]] | None = None,
    clean_slugs: set[str] | None = None,
    record_offers: bool = True,
    environ: dict[str, str] | None = None,
) -> list[str]:
    """Return 'On your map:' lines for one tool call, or [] when gated off / nothing matches."""
    if is_helper:
        return []
    if not map_reminder_enabled(environ):
        return []
    if not is_hook_turn_allowed(workflow):
        return []

    refs = extract_refs_from_tool_call(tool_name, tool_input)
    shape_list = [s for s in shapes if s]
    if not refs and not shape_list:
        return []

    root = wiki_root or (Path((environ or os.environ).get("ORION_DIG_HOME") or "/mnt/orion-fcc") / "wiki")
    if pages_by_slug is None or clean_slugs is None:
        from orion.dig.wiki import load_map_index
        pages_by_slug, clean_slugs = load_map_index(root, current_turn_id=turn_id, environ=environ)

    ways, pages = select_reminders(
        root,
        pages_by_slug=pages_by_slug,
        clean_slugs=clean_slugs,
        refs=refs,
        shapes=shape_list,
        shown_this_turn=shown_this_turn,
        review_turn=is_review_turn(workflow),
    )
    if not ways and not pages:
        return []

    if shown_this_turn is not None:
        for w in ways:
            shown_this_turn.add(w["slug"])
        for p in pages:
            shown_this_turn.add(p["slug"])

    if record_offers:
        for w in ways:
            append_way_event(
                root,
                "offered",
                w["slug"],
                turn_id=turn_id,
                spot=w.get("matched_spot"),
                seat=w.get("seat"),
                by="code",
                review=is_review_turn(workflow) or None,
            )

    return format_reminder_lines(ways, pages)


DEFAULT_STATE_DIR = Path("/tmp/orion-map-reminders")
STATE_MAX_AGE_SEC = 24 * 3600.0  # longer than any turn


def hook_entry(python_bin: str = "python3") -> dict[str, Any]:
    """Claude Code PostToolUse hook entry for repeat_failure_breaker_argv."""
    return {
        "matcher": "Bash|Read",
        "hooks": [{"type": "command", "command": f"{python_bin} {Path(__file__).resolve()}"}],
    }


def _load_shown(state_file: Path) -> set[str]:
    try:
        data = __import__("json").loads(state_file.read_text(encoding="utf-8"))
        return set(data) if isinstance(data, list) else set()
    except (OSError, ValueError):
        return set()


def _save_shown(state_file: Path, shown: set[str]) -> None:
    try:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(__import__("json").dumps(sorted(shown)), encoding="utf-8")
    except OSError:
        pass


def _env_from_claude_env_file(env: Mapping[str, str]) -> dict[str, str]:
    """Merge per-turn exports from CLAUDE_ENV_FILE (warm chat slots) into a copy of env."""
    merged = dict(env)
    env_file = (merged.get("CLAUDE_ENV_FILE") or "").strip()
    if not env_file:
        return merged
    try:
        for line in Path(env_file).read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip("'\"")
            if k and k not in merged:
                merged[k] = v
    except OSError:
        pass
    return merged


def _state_file(turn_id: str, state_dir: Path | None = None) -> Path:
    sdir = state_dir or DEFAULT_STATE_DIR
    safe_tid = re.sub(r"[^A-Za-z0-9_.-]", "_", turn_id)[:96]
    return sdir / f"{safe_tid}.json"


def load_shown_this_turn(turn_id: str, *, state_dir: Path | None = None) -> set[str]:
    if not turn_id:
        return set()
    return _load_shown(_state_file(turn_id, state_dir))


def save_shown_this_turn(turn_id: str, shown: set[str], *, state_dir: Path | None = None) -> None:
    if not turn_id:
        return
    _save_shown(_state_file(turn_id, state_dir), shown)


def _checks_file(turn_id: str, state_dir: Path | None = None) -> Path:
    return _state_file(turn_id, state_dir).with_suffix(".checks")


def _count_check(turn_id: str, state_dir: Path | None = None) -> None:
    """One byte per run. Hooks of parallel tool calls run at the same time, and an append never loses one."""
    try:
        path = _checks_file(turn_id, state_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as fh:
            fh.write(b".")
    except OSError:
        pass


def _sweep_old_state(state_dir: Path | None = None) -> None:
    """A turn whose process was killed never reaches its own clean-up, so each turn end removes what is older than STATE_MAX_AGE_SEC."""
    try:
        for path in (state_dir or DEFAULT_STATE_DIR).iterdir():
            if path.suffix in (".json", ".checks") and time.time() - path.stat().st_mtime > STATE_MAX_AGE_SEC:
                path.unlink(missing_ok=True)
    except OSError:
        pass


def take_turn_checks(turn_id: str, *, state_dir: Path | None = None) -> int:
    """How many tool calls this hook looked at in the turn. Deletes the turn's state files, so call it once, at the turn's end."""
    _sweep_old_state(state_dir)
    if not turn_id:
        return 0
    checks = _checks_file(turn_id, state_dir)
    try:
        n = checks.stat().st_size
    except OSError:
        n = 0
    for path in (checks, _state_file(turn_id, state_dir)):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    return n


def is_helper_context(payload: Mapping[str, Any] | None = None, env: Mapping[str, str] | None = None) -> bool:
    """True when running inside a helper/subagent (never show reminders to a helper)."""
    e = os.environ if env is None else env
    p = payload or {}
    return bool(
        p.get("parent_tool_use_id")
        or p.get("agent_id")
        or (e.get("ORION_IS_HELPER") or "").strip()
        or (e.get("CLAUDE_AGENT_ID") or "").strip()
    )


def handle_post_tool_use(
    payload: Mapping[str, Any],
    *,
    environ: dict[str, str] | None = None,
    state_dir: Path | None = None,
    wiki_root: Path | None = None,
) -> dict[str, Any] | None:
    """Handle one Claude Code PostToolUse JSON payload. Returns hookSpecificOutput dict or None."""
    env = _env_from_claude_env_file(os.environ if environ is None else environ)
    if not map_reminder_enabled(env):
        return None
    if is_helper_context(payload, env):
        return None
    turn_id = str(env.get("ORION_TURN_CORRELATION_ID") or "").strip()
    workflow = str(env.get("ORION_TURN_WORKFLOW") or "").strip()
    if not turn_id or not is_hook_turn_allowed(workflow):
        return None
    _count_check(turn_id, state_dir)

    tool_name = str(payload.get("tool_name") or "")
    tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), Mapping) else {}
    tool_response = payload.get("tool_response") or payload.get("tool_result") or ""
    resp_text = tool_response if isinstance(tool_response, str) else str(tool_response)

    shapes: list[str] = []
    if tool_name == "Bash":
        cmd = str(tool_input.get("command") or "")
        if "orion.dig" in cmd or re.search(r"(?:^|[\s;&|])dig\s+", cmd):
            from orion.ways.shapes import dig_outcome_from_result, shapes_from_dig_outcome
            # Extract dig subcommand if present
            m = re.search(r"(?:orion\.dig|dig)\s+([a-z][a-z0-9_-]*)", cmd)
            subcmd = m.group(1) if m else ""
            if subcmd and subcmd != "wiki":
                outcome = dig_outcome_from_result(subcmd, resp_text)
                shapes = shapes_from_dig_outcome(outcome, command=subcmd)

    shown = load_shown_this_turn(turn_id, state_dir=state_dir)
    lines = reminders_for_tool_call(
        tool_name=tool_name,
        tool_input=tool_input,
        workflow=workflow,
        turn_id=turn_id,
        is_helper=False,
        shapes=shapes,
        shown_this_turn=shown,
        wiki_root=wiki_root,
        environ=env,
    )
    if not lines:
        return None
    save_shown_this_turn(turn_id, shown, state_dir=state_dir)
    return {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "\n".join(lines),
        }
    }


def _main() -> int:
    import json
    import sys

    try:
        raw = sys.stdin.read()
        if not raw.strip():
            return 0
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            return 0
        out = handle_post_tool_use(payload)
        if out is not None:
            sys.stdout.write(json.dumps(out) + "\n")
    except Exception:  # noqa: BLE001 -- PostToolUse hook must fail open and never break a tool call
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
