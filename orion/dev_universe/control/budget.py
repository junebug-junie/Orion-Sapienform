"""The handoff budget: when a session should hand off to a fresh one.

A session's kind comes from its own edits so far (no word lists):

- design: at least half of the repo files it edited are .md under docs/  -> 4 prompts
- build: it edited code or config, and design does not hold              -> 7 prompts
- unknown: no edits yet                                                    -> 5 prompts
- prime: the Prime seat                                                    -> 10 prompts

It hands off at its prompt budget or when context passes CONTEXT_LIMIT_TOKENS, whichever
comes first. Context use is the last assistant message's input + cache_creation + cache_read
tokens. The limit is a token count, not a share of the window, because the window is a guess:
a session past 200,000 tokens is assumed to have 1,000,000, and 60% of that is past the point
where a working session compacts (about 363,000 to 381,000 tokens, issue #5229).

context_share and window are still reported, as facts about a handoff. They trigger nothing.
The window is 1,000,000 when the model id ends in "[1m]" or the session already went past
200,000 tokens, else 200,000 (DEV_UNIVERSE_CONTEXT_WINDOW overrides).

Once a session has passed the limit the trigger stays fired, so a compaction that shrinks the
context does not cancel it. That is read from the highest count in the transcript, which keeps
its lines from before a compaction, so a lost state file does not cancel it either.

The transcript is read incrementally: the caller keeps the scan state (byte offset and
counts) between prompts, so each prompt reads only the new lines. Typed prompts use the
same human-turn filter as orion.dev_economics.claude_code_ingest; edited files use the
same edit tools and path rules as orion.dev_universe.snapshot.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

from orion.dev_economics.claude_code_ingest import _is_real_typed_human_turn
from orion.dev_universe.snapshot import _EDIT_TOOLS, _resolve, worktree_of

BUDGETS = {"design": 4, "build": 7, "unknown": 5, "prime": 10}
# Under the point where a working session compacts (363,801 at the lowest, transcripts of 2026-12-08 to 12-22),
# with room to finish a step and write the handoff page. Of 161 handoffs, the median went 30,000 tokens past the
# limit first and the 90th percentile 66,000; two went past 114,000, and would compact first from here.
# It was 160,000, set under the lowest compaction seen (200,242). Every compaction below 363,801 with a known
# cause came after about 54 minutes idle. At 160,000 the median successor made its first edit at about 117,000.
# Two cases compact with no context note: a session past 200,000 but under this limit that sits idle that long
# (common), and a model with a true 200,000 window (about 167,000).
CONTEXT_LIMIT_TOKENS = 250_000
# Between tool calls, say it again only after the context moved this much.
TOOL_NUDGE_STEP_TOKENS = 20_000
# This many replies in a row without a token count means the transcript format changed, not one odd reply.
BLIND_REPLIES = 3
WINDOW_DEFAULT = 200_000
WINDOW_1M = 1_000_000
# A typed prompt is never this long; a tool-result line often is. Skipping long user lines
# keeps a scan of a large transcript fast.
MAX_USER_LINE = 256 * 1024
MAX_EDITS_KEPT = 500
PROJECTS_ROOT = Path.home() / ".claude" / "projects"
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def find_transcript(session_id: str, projects_root: Path | str | None = None) -> Path | None:
    """The transcript of a Claude session in this repo, or None:
    <projects_root>/*Orion-Sapienform*/<session id>.jsonl (newest when several match)."""
    if not isinstance(session_id, str) or not SESSION_RE.match(session_id):
        return None
    root = Path(projects_root) if projects_root is not None else PROJECTS_ROOT
    try:
        hits = [p for p in root.glob(f"*Orion-Sapienform*/{session_id}.jsonl") if p.is_file()]
    except OSError:
        return None
    if not hits:
        return None
    return max(hits, key=lambda p: p.stat().st_mtime)


def classify_kind(edited_paths: Iterable[str]) -> str:
    """design, build or unknown, from the distinct repo-relative paths a session edited."""
    rel: set[str] = set()
    for p in edited_paths:
        if not isinstance(p, str) or not p:
            continue
        wt = worktree_of(p) if p.startswith("/") else None
        if p.startswith("/") and wt is None:
            continue  # outside the repo (a handoff page, a scratch file): says nothing about the work
        r = wt[1] if wt else p
        if r:
            rel.add(r)
    if not rel:
        return "unknown"
    design = sum(1 for r in rel if r.startswith("docs/") and r.endswith(".md"))
    return "design" if design * 2 >= len(rel) else "build"


def context_window(model: str | None, env: dict[str, str] | None = None, max_seen: int | None = None) -> int:
    """The env override, else 1,000,000 for a "[1m]" model id, else 200,000. A session that
    already used more than 200,000 tokens must have the 1M window: checked 2026-12-09, the
    transcripts never carry "[1m]" in the model id (requestedModel or message.model), yet
    1,895 of the last 40 sessions' turns were past 200,000 tokens."""
    env = os.environ if env is None else env
    raw = (env.get("DEV_UNIVERSE_CONTEXT_WINDOW") or "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    if isinstance(model, str) and model.endswith("[1m]"):
        return WINDOW_1M
    return WINDOW_1M if isinstance(max_seen, int) and max_seen > WINDOW_DEFAULT else WINDOW_DEFAULT


_TOKEN_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def context_tokens(usage: Any) -> int | None:
    """None when the reply carries no token count at all. 0 is a real answer: Claude Code writes
    some replies with every count at zero."""
    if not isinstance(usage, dict) or not any(isinstance(usage.get(k), (int, float)) for k in _TOKEN_KEYS):
        return None
    total = 0
    for k in _TOKEN_KEYS:
        v = usage.get(k)
        if isinstance(v, (int, float)):
            total += int(v)
    return total


# Text the control plane types or launches with: a delivered message ("[from ..."), a flag
# ping to Prime ("[flag ..."), a successor's first prompt and Prime's first prompt. These land
# as typed user turns, but nobody typed them, so they never count against a budget.
# tests/test_control_budget.py checks every text server.py builds starts with one of these.
MACHINE_PREFIXES = ("[from ", "[flag ", "You are continuing lineage ",
                    "Run scripts/universe digest and tell Juniper")


def machine_typed(text: Any) -> bool:
    return isinstance(text, str) and text.lstrip().startswith(MACHINE_PREFIXES)


def counts_as_prompt(obj: dict) -> bool:
    """A typed human turn that the control plane did not type."""
    if not _is_real_typed_human_turn(obj):
        return False
    msg = obj.get("message")
    return not machine_typed(msg.get("content") if isinstance(msg, dict) else None)


def new_scan() -> dict[str, Any]:
    return {"offset": 0, "prompts": 0, "machine_prompts": 0, "edits": [], "context_tokens": None, "model": None,
            "entrypoint": None, "cwd": None}


def scan_transcript(path: Path | str, scan: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read the transcript from scan["offset"] to the last complete line and update the
    counts. Never raises on content. A transcript that shrank (rewritten) is read again; only the
    highest context seen is carried over."""
    scan = dict(scan or new_scan())
    try:
        fh = open(path, "rb")
    except OSError:
        return scan
    with fh:
        size = os.fstat(fh.fileno()).st_size
        if size < int(scan.get("offset") or 0):
            scan = {**new_scan(), "max_context_tokens": scan.get("max_context_tokens")}
        fh.seek(int(scan["offset"]))
        data = fh.read(size - int(scan["offset"]))
    end = data.rfind(b"\n")
    if end < 0:
        return scan
    edits: list[str] = list(scan.get("edits") or [])
    seen = set(edits)
    for raw in data[: end + 1].splitlines():
        is_user = b'"type":"user"' in raw or b'"type": "user"' in raw
        is_asst = b'"type":"assistant"' in raw or b'"type": "assistant"' in raw
        if not (is_user or is_asst):
            continue
        if is_user and not is_asst and len(raw) > MAX_USER_LINE:
            continue
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(obj, dict) or obj.get("isSidechain") is True:
            continue
        if scan.get("entrypoint") is None and isinstance(obj.get("entrypoint"), str):
            scan["entrypoint"] = obj["entrypoint"]
        if isinstance(obj.get("cwd"), str):
            scan["cwd"] = obj["cwd"]
        kind = obj.get("type")
        if kind == "user":
            if counts_as_prompt(obj):
                scan["prompts"] = int(scan.get("prompts") or 0) + 1
            elif _is_real_typed_human_turn(obj):
                scan["machine_prompts"] = int(scan.get("machine_prompts") or 0) + 1
        elif kind == "assistant":
            msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
            tokens = context_tokens(msg.get("usage"))
            if tokens:
                scan["context_tokens"] = tokens
                scan["max_context_tokens"] = max(int(scan.get("max_context_tokens") or 0), tokens)
            model = obj.get("requestedModel") if isinstance(obj.get("requestedModel"), str) else None
            model = model or (msg.get("model") if isinstance(msg.get("model"), str) else None)
            if model and not model.startswith("<"):
                scan["model"] = model
                # Replies in a row with no token count: the context check cannot see this session.
                scan["blind_replies"] = int(scan.get("blind_replies") or 0) + 1 if tokens is None else 0
            content = msg.get("content")
            for item in content if isinstance(content, list) else []:
                if not isinstance(item, dict) or item.get("type") != "tool_use" or item.get("name") not in _EDIT_TOOLS:
                    continue
                inp = item.get("input") if isinstance(item.get("input"), dict) else {}
                fp = inp.get("file_path") or inp.get("notebook_path")
                if isinstance(fp, str):
                    full = _resolve(fp, scan.get("cwd"))
                    if full not in seen and len(edits) < MAX_EDITS_KEPT:
                        seen.add(full)
                        edits.append(full)
    scan["edits"] = edits
    scan["offset"] = int(scan["offset"]) + end + 1
    return scan


def evaluate(scan: dict[str, Any], *, seat: str | None = None, pending_prompt: bool = True,
             env: dict[str, str] | None = None) -> dict[str, Any]:
    """Where this session stands. pending_prompt: count the prompt being submitted now
    (UserPromptSubmit runs before Claude Code writes it to the transcript).
    The result's context_latched: the session is, or once was, past CONTEXT_LIMIT_TOKENS."""
    kind = "prime" if seat == "prime" else classify_kind(scan.get("edits") or [])
    budget = BUDGETS[kind]
    prompts = int(scan.get("prompts") or 0) + (1 if pending_prompt else 0)
    window = context_window(scan.get("model"), env, scan.get("max_context_tokens"))
    tokens = scan.get("context_tokens")
    share = round(tokens / window, 4) if isinstance(tokens, int) and window else None
    reasons = []
    if prompts >= budget:
        reasons.append(f"prompt {prompts} of a {kind} budget of {budget}")
    context_latched = int(scan.get("max_context_tokens") or 0) >= CONTEXT_LIMIT_TOKENS
    context_hit = isinstance(tokens, int) and tokens >= CONTEXT_LIMIT_TOKENS
    if context_hit:
        reasons.append(f"context at {tokens:,} tokens, limit {CONTEXT_LIMIT_TOKENS:,}")
    elif context_latched:
        now = f"{tokens:,}" if isinstance(tokens, int) else "unknown"
        reasons.append(f"context passed {CONTEXT_LIMIT_TOKENS:,} tokens earlier (now {now})")
    return {"kind": kind, "budget": budget, "prompts": prompts, "context_tokens": tokens, "window": window,
            "context_share": share, "over": bool(reasons), "reason": "; ".join(reasons),
            "context_latched": bool(context_hit or context_latched)}


def nudge_due(prompts: int, first_nudge_at: int | None) -> bool:
    """After the first nudge, repeat at most every second prompt."""
    if first_nudge_at is None:
        return True
    return prompts >= first_nudge_at and (prompts - first_nudge_at) % 2 == 0


def tool_nudge_due(tokens: int | None, last_nudge_tokens: int | None) -> bool:
    """Between tool calls: the first time, then each time the context moved by
    TOOL_NUDGE_STEP_TOKENS. Moving down counts: a compaction may have dropped the note."""
    if last_nudge_tokens is None:
        return True
    return isinstance(tokens, int) and abs(tokens - last_nudge_tokens) >= TOOL_NUDGE_STEP_TOKENS
