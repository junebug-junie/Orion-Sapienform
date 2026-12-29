"""`dig turn-steps`: Orion's own earlier tool steps in one Hub chat, from cockpit_turn_sighting.

Spec: docs/superpowers/specs/2026-11-05-turn-working-notes-design.md (Patch 1). Read-only:
every query runs through ReadOnlyPsql (orion_readonly role, READ ONLY transaction).
This is the exact record; working notes (orion/harness/working_notes.py) are the short version.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Iterable

from orion.harness.working_notes import _HELPER_TOOLS, _marked_words, outside_reason, outside_result, result_text

SESSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
MAX_TURNS = 5
RESULT_CHARS = 300
ACTION_CHARS = 240

# One motor_hop's tool blocks, trimmed in SQL: big inputs (a Write's content) and tool results
# never leave the DB whole, and jsonb text escapes newlines, so each row is one short CSV line.
CONTENT_SQL = """
(SELECT jsonb_agg(jsonb_build_object(
          'type', b->>'type', 'id', b->>'id', 'name', b->>'name', 'tool_use_id', b->>'tool_use_id',
          'is_error', b->'is_error',
          'input', CASE WHEN length(((b->'input') - 'content' - 'new_string' - 'old_string')::text) > 2000
                        THEN jsonb_build_object('truncated',
                               left(((b->'input') - 'content' - 'new_string' - 'old_string')::text, 600),
                               'run_in_background', (b->'input')->'run_in_background')
                        ELSE (b->'input') - 'content' - 'new_string' - 'old_string' END,
          'content', left(CASE jsonb_typeof(b->'content')
                            WHEN 'string' THEN b->>'content'
                            WHEN 'array' THEN (SELECT string_agg(x->>'text', ' ')
                                                 FROM jsonb_array_elements(b->'content') x)
                          END, 400)))
   FROM jsonb_array_elements(CASE jsonb_typeof(s.raw->'step'->'raw'->'message'->'content')
                               WHEN 'array' THEN s.raw->'step'->'raw'->'message'->'content'
                               ELSE '[]'::jsonb END) b
  WHERE b->>'type' IN ('tool_use', 'tool_result'))::text
""".strip()

# Last <n> chat turns of this Hub session that ran a tool, then their content-bearing steps.
SQL = """
WITH turns AS (
  SELECT c.correlation_id, c.created_at
    FROM chat_history_log c
   WHERE c.session_id = '{sid}'
     AND c.correlation_id IS NOT NULL
     AND EXISTS (SELECT 1 FROM cockpit_turn_sighting s
                  WHERE s.correlation_id = c.correlation_id AND s.stage = 'motor_hop'
                    AND s.raw->'step'->'raw'->'message'->'content' @> '[{{"type": "tool_use"}}]')
   ORDER BY c.created_at DESC
   LIMIT {n}
)
SELECT s.correlation_id, s.seq, t.created_at AS turn_at, s.ts,
       COALESCE(s.raw->'step'->'raw'->>'parent_tool_use_id', '') AS parent_tool_use_id,
       COALESCE((s.raw->'step'->'raw'->'tool_use_result')::text, '') AS tool_use_result,
       {content} AS content
  FROM cockpit_turn_sighting s JOIN turns t USING (correlation_id)
 WHERE s.stage = 'motor_hop'
   AND s.raw->'step'->'raw'->>'type' IN ('assistant', 'user')
 ORDER BY t.created_at, s.seq
"""


def build_sql(session_id: str, turns: int) -> str:
    if not SESSION_RE.fullmatch(session_id or ""):
        raise ValueError(f"chat id must be a plain id (letters, digits, - _), got {session_id!r}")
    return SQL.format(sid=session_id, n=max(1, min(int(turns), MAX_TURNS)), content=CONTENT_SQL)


@dataclass
class Step:
    correlation_id: str
    turn_at: str
    ts: str
    tool: str
    action: str
    status: str = "no result seen"
    result: str = ""
    outside: bool = False


def _one_line(text: str, limit: int) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def action_of(name: str, inp: dict[str, Any]) -> str:
    for key in ("command", "file_path", "path", "pattern", "url", "query"):
        if inp.get(key):
            return _one_line(str(inp[key]), ACTION_CHARS)
    return _one_line(json.dumps(inp, sort_keys=True, default=str), ACTION_CHARS) if inp else ""


def parse_rows(rows: Iterable[dict[str, str]]) -> list[Step]:
    """tool_use blocks in order, each joined to its tool_result by id.

    A helper's (Agent/Task) report is hidden whenever any of its child calls took in
    outside content, or when the helper itself ran in the background, was nested, or failed.
    """
    steps: list[Step] = []
    by_id: dict[str, Step] = {}
    parent_of: dict[str, str] = {}  # child tool_use_id -> parent helper tool_use_id
    seen_children: dict[str, int] = {}  # helper tool_use_id -> count of child tool_use calls

    def _taint_ancestors(tid: str) -> None:
        seen: set[str] = set()
        cur = parent_of.get(tid)
        while cur and cur not in seen:
            seen.add(cur)
            pstep = by_id.get(cur)
            if pstep is not None:
                pstep.outside = True
                if pstep.result:
                    pstep.result = "(outside content; not shown here)"
            cur = parent_of.get(cur)

    for row in rows:
        try:
            content = json.loads(row.get("content") or "null")
        except ValueError:
            continue
        if not isinstance(content, list):
            continue
        parent_id = str(row.get("parent_tool_use_id") or "").strip() or None
        tur_raw = row.get("tool_use_result")
        tur: dict[str, Any] | None = None
        if isinstance(tur_raw, str) and tur_raw.strip():
            try:
                parsed_tur = json.loads(tur_raw)
                if isinstance(parsed_tur, dict):
                    tur = parsed_tur
            except ValueError:
                tur = None
        has_tur_col = "tool_use_result" in row
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                inp = block.get("input") if isinstance(block.get("input"), dict) else {}
                name = str(block.get("name") or "")
                if parent_id:
                    seen_children[parent_id] = seen_children.get(parent_id, 0) + 1
                is_helper = name in _HELPER_TOOLS
                is_outside = (
                    (bool(inp.get("run_in_background")) or parent_id is not None)
                    if is_helper
                    else outside_reason(name, inp) is not None
                )
                step = Step(row.get("correlation_id", ""), row.get("turn_at", ""), row.get("ts", ""),
                            name or "?", action_of(name, inp), outside=is_outside)
                steps.append(step)
                bid = str(block.get("id") or "")
                if bid:
                    by_id[bid] = step
                    if parent_id:
                        parent_of[bid] = parent_id
                if is_outside and parent_id:
                    if bid:
                        _taint_ancestors(bid)
                    elif (pstep := by_id.get(parent_id)) is not None:
                        pstep.outside = True
                        if pstep.result:
                            pstep.result = "(outside content; not shown here)"
            elif block.get("type") == "tool_result":
                tuid = str(block.get("tool_use_id") or "")
                step = by_id.get(tuid)
                if step is None:
                    continue
                step.status = "failed" if block.get("is_error") else "ok"
                # Never replay outside text: a later clean turn could copy it into its notes.
                # CONTENT_SQL cuts results to 400 chars, so a reading receipt fails to parse
                # here and is hidden (fails closed).
                if step.tool in _HELPER_TOOLS:
                    if block.get("is_error"):
                        step.outside = True
                    elif tur is not None:
                        cnt = tur.get("totalToolUseCount")
                        if (
                            tur.get("isAsync")
                            or tur.get("status") == "async_launched"
                            or str(tur.get("status") or "").lower() in ("failed", "error", "killed", "timeout", "cancelled")
                            or not (isinstance(cnt, int) and not isinstance(cnt, bool))
                            or cnt > seen_children.get(tuid, 0)
                        ):
                            step.outside = True
                    elif has_tur_col:
                        # Helper finished without a tool_use_result count -> fail closed.
                        step.outside = True
                res_txt = result_text(block.get("content"))
                step.outside = (
                    step.outside
                    or outside_result(step.tool, block.get("content"))
                    or bool(_marked_words(res_txt))
                )
                if step.outside and tuid in parent_of:
                    _taint_ancestors(tuid)
                step.result = "(outside content; not shown here)" if step.outside else res_txt
    return steps


def render(steps: list[Step], session_id: str) -> list[str]:
    if not steps:
        return [f"no recorded tool steps in chat {session_id} (a turn may have only replied)"]
    lines: list[str] = []
    current = None
    for i, s in enumerate(steps, 1):
        if s.correlation_id != current:
            current = s.correlation_id
            lines.append(f"turn {s.turn_at[:16]}Z (corr {s.correlation_id[:8]}):")
        lines.append(f"  {i}. {s.ts[11:16]}Z {s.tool}: {s.action}")
        lines.append(f"     -> {s.status}: {_one_line(s.result, RESULT_CHARS)}")
    return lines
