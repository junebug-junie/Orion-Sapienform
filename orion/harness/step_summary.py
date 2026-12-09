"""One-line summaries of harness motor steps. Pure: starts no process.

Split out of orion/harness/fcc_motor.py (safe-sandbox Swing C, issue #4407) so the Hub can
summarize relayed steps without importing the module that starts claude. fcc_motor imports
these names back, so existing callers keep working.
"""
from __future__ import annotations

from typing import Any, Dict, List

from orion.fcc.context_budget import summarize_context_risk_suffix


def _tool_result_body_text(body: Any) -> str:
    if isinstance(body, str):
        return body
    if isinstance(body, list):
        parts = [
            str(b.get("text"))
            for b in body
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        ]
        return "\n".join(parts)
    return ""


#: Appended to a tool_result receipt cut at its cap. The finalize judge and the repair read
#: receipts, not the full result the motor read: what a cut receipt does not show is unknown to
#: them, never evidence that the draft invented it (harness_finalize_reflect.j2, orion_response_repair.j2).
TOOL_RESULT_CUT_MARK = "[receipt cut: first {shown} of {total} chars shown; the motor read the full result]"


def _summarize_content_blocks(
    content: Any,
    *,
    text_cap: int = 500,
    tool_result_cap: int = 600,
) -> str:
    """Compact one-line summary of a claude message's content blocks.

    Covers text, tool_use, and tool_result so downstream finalize/reflect
    passes can see that (and what) tools returned — not just an empty role tag.
    """
    if not isinstance(content, list):
        return ""
    parts: List[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = str(block.get("type") or "")
        if btype == "text" and isinstance(block.get("text"), str) and block["text"].strip():
            parts.append(block["text"].strip()[:text_cap])
        elif btype == "tool_use":
            name = str(block.get("name") or "tool")
            args = block.get("input")
            arg_str = ""
            if isinstance(args, dict) and args:
                bits = [f"{k}={str(v)[:60]}" for k, v in list(args.items())[:4]]
                arg_str = "(" + ", ".join(bits) + ")"
            parts.append(f"tool_use {name}{arg_str}")
        elif btype == "tool_result":
            text = _tool_result_body_text(block.get("content"))
            err = " [error]" if block.get("is_error") else ""
            size = f" ({len(text)} chars)" if text else ""
            body = text.strip()
            snippet = f": {body[:tool_result_cap]}" if body else ""
            if len(body) > tool_result_cap:
                # Live 2026-11-25 (corr 8297d0c3): a memory lookup returned 1,822 chars, the judge saw
                # the first 600 with no sign of a cut, called the draft's facts from the rest
                # "unsupported", and the repair turned a right answer into "not in my records".
                snippet += f" {TOOL_RESULT_CUT_MARK.format(shown=tool_result_cap, total=len(body))}"
            parts.append(f"tool_result{err}{size}{snippet}")
    return " | ".join(p for p in parts if p)


def summarize_harness_step(step: Dict[str, Any], *, index: int) -> str:
    if not isinstance(step, dict):
        return f"[{index}] step"
    stype = str(step.get("type") or "event")
    raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
    if not isinstance(raw, dict):
        return f"[{index}] {stype}"
    rtype = str(raw.get("type") or stype)

    if rtype in ("assistant", "user"):
        message = raw.get("message") if isinstance(raw.get("message"), dict) else raw
        summary = _summarize_content_blocks(message.get("content"))
        if summary:
            return f"[{index}] {rtype}: {summary}" + summarize_context_risk_suffix(step)
        return f"[{index}] {rtype}" + summarize_context_risk_suffix(step)
    if rtype == "result":
        result = raw.get("result")
        if isinstance(result, str) and result.strip():
            return f"[{index}] result: {result.strip()[:500]}"
    if rtype == "system":
        subtype = raw.get("subtype") or raw.get("system_subtype")
        base = f"[{index}] system {subtype}" if subtype else f"[{index}] system"
        return base + summarize_context_risk_suffix(step)
    base = f"[{index}] {rtype}"
    return base + summarize_context_risk_suffix(step)


def _extract_tool_name(step: Dict[str, Any]) -> str | None:
    raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
    if not isinstance(raw, dict):
        return None
    message = raw.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if not isinstance(content, list):
        return None
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_use" and isinstance(block.get("name"), str):
            return block["name"]
    return None
