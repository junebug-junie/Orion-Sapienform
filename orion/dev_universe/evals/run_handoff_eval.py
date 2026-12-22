"""How handoffs went: one line per handoff, then a JSON summary per budget kind. Read-only.

For each `handoff` in the coordination log whose successor bound (a `session_bound` for its
spawn id), it reads the successor's transcript
(~/.claude/projects/*Orion-Sapienform*/<session>.jsonl) and prints:

- kind: the predecessor's budget kind at handoff (design, build, unknown, prime)
- prompts: typed prompts the predecessor used
- context: the predecessor's context share at handoff
- before_first_edit: typed prompts the successor spent before its first edit. The handoff
  prompt counts too when Claude Code records it as a typed turn (UNVERIFIED on a live
  successor). "none" means it never edited; "no transcript" means none was found.

The last number is the rework number that tunes the budgets: a successor that needs many
prompts before it can edit again lost context in the handoff.

    PYTHONPATH=. python orion/dev_universe/evals/run_handoff_eval.py [--state DIR] [--projects DIR]

With --compactions-since 2026-12-16T00:00:00Z it prints one line instead: how many automatic
compactions interactive sessions had since then, and how many came with no handoff note first.
`untold_idle_under_limit` is the part of those that no note could reach: the session sat idle and had
never passed the limit. The rest passed the limit, or was busy, and points at the hook instead.
--list prints each compaction first: tokens, idle minutes and the kind of line before it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orion.dev_universe.control.budget import CONTEXT_LIMIT_TOKENS, PROJECTS_ROOT, counts_as_prompt, find_transcript  # noqa: E402
from orion.dev_universe.control.handoff import spawn_bindings  # noqa: E402
from orion.dev_universe.control.log import EventLog  # noqa: E402
from orion.dev_universe.snapshot import _EDIT_TOOLS  # noqa: E402

NOTE = b"[Claude universe handoff]"


def prompts_before_first_edit(transcript: Path) -> int | None:
    """Typed prompts before the first edit tool call in the main thread, or None if it never edited."""
    prompts = 0
    with transcript.open("rb") as fh:
        for raw in fh:
            try:
                obj = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(obj, dict) or obj.get("isSidechain") is True:
                continue
            if obj.get("type") == "user" and counts_as_prompt(obj):
                prompts += 1
            elif obj.get("type") == "assistant":
                msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
                content = msg.get("content")
                for item in content if isinstance(content, list) else []:
                    if isinstance(item, dict) and item.get("type") == "tool_use" and item.get("name") in _EDIT_TOOLS:
                        return prompts
    return None


def rows(state: Path | str | None, projects: Path | str | None) -> list[dict[str, Any]]:
    events = EventLog(state).all()
    bound = spawn_bindings(events)
    out = []
    for h in events:
        if h.get("kind") != "handoff":
            continue
        succ = bound.get(h.get("spawn_id"))
        if not succ:
            continue
        path = find_transcript(succ, projects)
        out.append({"at": h.get("at"), "lineage": h.get("lineage"), "from_session": h.get("from_session"),
                    "successor": succ, "kind": h.get("budget_kind") or "unrecorded", "prompts": h.get("prompts"),
                    "context_tokens": h.get("context_tokens"),
                    "context_share": h.get("context_share"), "facts_source": h.get("facts_source"),
                    "window": h.get("window"), "reason": h.get("reason"), "context_latched": h.get("context_latched"),
                    "transcript": str(path) if path else None,
                    "before_first_edit": prompts_before_first_edit(path) if path else None})
    return out


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.fmean(xs), 3) if xs else None


def summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    by: dict[str, list[dict]] = {}
    for r in items:
        by.setdefault(r["kind"], []).append(r)
    out = {}
    for kind, rs in sorted(by.items()):
        edited = [r["before_first_edit"] for r in rs if r["before_first_edit"] is not None]
        out[kind] = {"handoffs": len(rs), "with_transcript": sum(1 for r in rs if r["transcript"]),
                     "mean_prompts": _mean([r["prompts"] for r in rs]),
                     "with_context_tokens": sum(1 for r in rs if r["context_tokens"]),
                     # Compare tokens, not the share: the guessed window jumps from 200,000 to 1,000,000.
                     "mean_context_tokens": _mean([r["context_tokens"] for r in rs]),
                     "mean_context_share": _mean([r["context_share"] for r in rs]),
                     "mean_before_first_edit": _mean(edited),
                     "median_before_first_edit": statistics.median(edited) if edited else None,
                     "never_edited": sum(1 for r in rs if r["transcript"] and r["before_first_edit"] is None)}
    return out


# Idle compactions come after 53.8 minutes or more, working ones within a minute (105 of them, 2026-12-08 to 12-22).
IDLE_MINUTES = 10


def _when(text: Any) -> datetime:
    return datetime.fromisoformat(str(text).replace("Z", "+00:00"))


def _line_before(raw: bytes | None, at: datetime) -> tuple[float | None, str | None]:
    """Minutes from the last message line to `at`, and what that line was (assistant:end_turn, user:tool_result)."""
    try:
        obj = json.loads(raw or b"")
        minutes = round((at - _when(obj["timestamp"])).total_seconds() / 60, 1)
    except (ValueError, KeyError, TypeError):
        return None, None
    msg = obj.get("message") if isinstance(obj.get("message"), dict) else {}
    content = msg.get("content")
    last = content[-1].get("type") if isinstance(content, list) and content and isinstance(content[-1], dict) else "text"
    return minutes, f"{obj.get('type')}:{msg.get('stop_reason') or last}"


def untold_compactions(projects: Path | str | None, since: str, items: list[dict] | None = None) -> dict[str, int]:
    """Automatic compactions at or after `since` (an ISO time, UTC) in interactive sessions, and how many
    had no handoff note earlier in the same transcript. The number issue #5229 is about.
    items, when given, gets one dict per compaction."""
    root = Path(projects) if projects is not None else PROJECTS_ROOT
    got = {"compactions": 0, "sessions": 0, "untold": 0, "untold_sessions": 0, "untold_idle_under_limit": 0}
    cut = _when(since)
    cut = cut if cut.tzinfo else cut.replace(tzinfo=timezone.utc)
    for path in root.glob("*Orion-Sapienform*/*.jsonl"):
        if path.stat().st_mtime < cut.timestamp():
            continue
        told, headless, hits = False, False, []
        before, peak = None, 0
        with path.open("rb") as fh:
            for raw in fh:
                if (b'"type":"user"' in raw or b'"type":"assistant"' in raw) and b'"isSidechain":true' not in raw:
                    before = raw
                if not any(k in raw for k in (b"compact_boundary", NOTE, b'"entrypoint":"sdk')):
                    continue
                try:
                    obj = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                headless = headless or str(obj.get("entrypoint") or "").startswith("sdk")
                att = obj.get("attachment")
                if isinstance(att, dict) and att.get("type") == "hook_additional_context" and NOTE in raw:
                    told = True
                meta = obj.get("compactMetadata")
                if obj.get("subtype") == "compact_boundary" and isinstance(meta, dict):
                    peak = max(peak, int(meta.get("preTokens") or 0))
                    if meta.get("trigger") == "auto" and _when(obj.get("timestamp")) >= cut:
                        minutes, line = _line_before(before, _when(obj["timestamp"]))
                        hits.append({"at": obj["timestamp"], "session": path.stem, "tokens": meta.get("preTokens"),
                                     "highest_tokens": peak, "idle_minutes": minutes, "line_before": line, "told": told})
        if hits and not headless:
            got["compactions"] += len(hits)
            got["sessions"] += 1
            untold = [h for h in hits if not h["told"]]
            got["untold"] += len(untold)
            got["untold_sessions"] += 1 if untold else 0
            got["untold_idle_under_limit"] += sum(1 for h in untold if (h["idle_minutes"] or 0) >= IDLE_MINUTES
                                                  and 0 < h["highest_tokens"] < CONTEXT_LIMIT_TOKENS)
            if items is not None:
                items.extend(hits)
    return got


def main(argv: list[str] | None = None, out=None) -> int:
    out = out or sys.stdout
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--state", default=None, help="the dev-universe state folder (default ~/.orion/dev-universe)")
    ap.add_argument("--projects", default=None, help="Claude Code projects folder (default ~/.claude/projects)")
    ap.add_argument("--compactions-since", metavar="ISO_TIME",
                    help="only count automatic compactions since then, and how many came with no handoff note first")
    ap.add_argument("--list", action="store_true", help="with --compactions-since: print each compaction first, lowest tokens first")
    args = ap.parse_args(argv)
    if args.compactions_since:
        each: list[dict] = []
        got = untold_compactions(args.projects, args.compactions_since, each)
        for h in sorted(each, key=lambda h: h["tokens"] or 0) if args.list else []:
            print(f"{h['at']} {h['session'][:8]} tokens={h['tokens']} highest={h['highest_tokens']} "
                  f"idle_minutes={h['idle_minutes']} line_before={h['line_before']} told={h['told']}", file=out)
        print(json.dumps(got), file=out)
        return 0
    items = rows(args.state, args.projects)
    for r in items:
        bfe = r["before_first_edit"] if r["before_first_edit"] is not None else ("none" if r["transcript"] else "no transcript")
        print(f"{r['at']} {r['kind']} prompts={r['prompts']} context_tokens={r['context_tokens']} share={r['context_share']} of {r['window']} "
              f"successor={str(r['successor'])[:8]} before_first_edit={bfe}", file=out)
    if not items:
        print("no handoff with a bound successor in the log", file=out)
    print(json.dumps(summary(items), indent=2, sort_keys=True), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
