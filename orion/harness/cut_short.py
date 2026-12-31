"""Cut-short turns: build the draft from what the turn actually found.

When the FCC motor stops a still-working turn (time budget, stalled step,
oversized stream line, context ceiling) it hands back only the LAST assistant
text fragment. On a long investigation that fragment is almost always a
lead-in -- live 2026-10-01: "Let me check what `outcome_from_followup`
produces:" -- and finalize/repair then turned it into an "answer", or into
"I cannot complete this investigation... hit a context wall". Both are empty
shells (CLAUDE.md, "No empty-shell cognition").

This module keeps an ordered, bounded record of the turn's real findings --
the assistant's own interim text and every tool result, paired with the call
that produced it -- and, when a turn is cut short, builds a draft that says
plainly it was cut short and then lists those findings. No synthesis is
invented here: every line is something the turn itself saw or wrote.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

# The motor's context guard (orion/harness/fcc_motor.py). It used to be
# `fcc_draft_length_ceiling_exceeded`, which was never about the draft (live
# 2026-10-01: drafts were 74-546 chars) -- it was a running total of everything
# the turn ever saw, never reset when the claude CLI compacted. The total is now
# rebased on every `compact_boundary`, so this only fires when the ESTIMATED
# LIVE CONTEXT passes the lane window. Old rows keep the old name.
FCC_CONTEXT_CEILING_ERROR_CODE = "fcc_context_ceiling_exceeded"
LEGACY_FCC_CONTEXT_CEILING_ERROR_CODE = "fcc_draft_length_ceiling_exceeded"

# Motor error codes that mean "the motor stopped a turn that was still working".
# Pre-spawn refusals, MCP preflight failures, provider errors and non-zero exits
# are not cut-short turns -- nothing (or nothing trustworthy) ran.
# fcc_turn_end_review_ceiling is absent on purpose. That cut keeps the answer
# written before the review. Adding it here would replace that answer with a
# findings dump (issue #4968). fcc_late_message_cut (orion/fcc/interject.py) is absent for the same reason.
CUT_SHORT_CODES = frozenset(
    {
        FCC_CONTEXT_CEILING_ERROR_CODE,
        # Pre-rename spelling; kept so a mixed-version deploy still routes here.
        LEGACY_FCC_CONTEXT_CEILING_ERROR_CODE,
        "fcc_timeout",
        "fcc_stream_stalled",
        "fcc_stream_line_limit",
        # Not a motor error frame: the runner sets it when the turn's final answer is a tool call
        # written as text that never ran, even after the motor's one resume (fcc_motor.
        # _resume_text_tool_call). The turn stopped mid-work exactly like the codes above.
        "fcc_text_tool_call",
    }
)
TEXT_TOOL_CALL_CODE = "fcc_text_tool_call"
# A governor restart (a deploy) cut the turn before it finished; the governor sends it as the
# turn's grounding_status. Not in CUT_SHORT_CODES: the turn left no draft to mark. Hub shows
# GOVERNOR_RESTART_CUT_TEXT in its place (orion/hub/turn_orchestrator.py).
GOVERNOR_RESTART_CUT_CODE = "governor_restart_cut"
GOVERNOR_RESTART_CUT_TEXT = "The harness governor restarted and cut this turn off. Send the message again."

CUT_SHORT_MARKER = "[Cut short - not a finished answer.]"
# Tolerant match so a re-rendered marker (em dash, case) is not doubled.
_MARKER_RE = re.compile(r"^\s*\[cut short\b", re.IGNORECASE)

# PRIVACY BOUNDARY: tool output used to reach only the finalize LLM (via step
# summaries). A cut-short draft puts excerpts of it in user-visible text, chat
# history and curiosity journals, so every excerpt is capped short and scrubbed
# of credential-shaped values first. This is a best-effort scrub, not a DLP.
_SECRET_PATTERNS = (
    # Before the key=value rule, which would otherwise eat only the word "Bearer".
    re.compile(r"(?i)(bearer\s+)([A-Za-z0-9\-._~+/]+=*)"),
    # KEY=value / "key": "value" where the key name looks like a credential.
    re.compile(
        r"(?i)([A-Za-z0-9_\-]*(?:PASSWORD|PASSWD|SECRET|TOKEN|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|AUTH)[A-Za-z0-9_\-]*"
        r"[\"']?\s*[:=]\s*[\"']?)([^\s\"',;]+)"
    ),
    re.compile(r"(://[^/\s:@]+:)([^@\s/]+)(@)"),
    re.compile(r"\b(sk-|ghp_|gho_|github_pat_|xox[abp]-|AKIA)([A-Za-z0-9_\-]{8,})"),
)


def scrub_secrets(text: str) -> str:
    out = str(text or "")
    for pattern in _SECRET_PATTERNS:
        if pattern.groups == 3:
            out = pattern.sub(lambda m: f"{m.group(1)}[redacted]{m.group(3)}", out)
        else:
            out = pattern.sub(lambda m: f"{m.group(1)}[redacted]", out)
    return out

_REASON_TEXT = {
    "fcc_context_ceiling_exceeded": "its context filled past the lane's window",
    "fcc_draft_length_ceiling_exceeded": "its context filled past the lane's window",
    "fcc_timeout": "its time budget ran out",
    "fcc_stream_stalled": "one step stalled past the per-step limit",
    "fcc_stream_line_limit": "one step produced output too large to read",
    "fcc_text_tool_call": "its next step, a tool call, came back as plain text and never ran",
}

_TEXT_CAP = 600
_TOOL_RESULT_CAP = 300
_TOOL_ARGS_CAP = 160
_CORRECTION_RESULTS_MAX = 50
_CORRECTION_RESULT_CAP = 2000
# A curiosity result fits the 12000-char MCP budget; keep all of it so a focus id is never cut off.
_FOCUS_RESULT_CAP = 13000
_LAST_TEXT_CAP = 4000
# Total budget for the findings section. Finalize/reflect/repair read this
# draft, so it must stay far below a lane window; the tail is kept because the
# latest findings are the ones the turn was acting on when it stopped.
DEFAULT_FINDINGS_CHAR_BUDGET = 8000


def is_cut_short_code(code: str | None) -> bool:
    return str(code or "").strip() in CUT_SHORT_CODES


def is_cut_short_reply(text: str | None, grounding_status: str | None = None) -> bool:
    """A finished turn whose reply is the cut-short draft (its code, or the marker in any case or dash): no answer."""
    return is_cut_short_code(grounding_status) or _MARKER_RE.match(str(text or "")) is not None


def _raw(step: dict[str, Any]) -> dict[str, Any]:
    raw = step.get("raw") if isinstance(step.get("raw"), dict) else step
    return raw if isinstance(raw, dict) else {}


def _one_line(text: str, cap: int) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= cap else flat[: cap - 3] + "..."


def _keep_lines(text: str, cap: int) -> str:
    """Orion's own prose: keep its paragraphs, indent continuation lines."""
    body = str(text).strip()
    if len(body) > cap:
        body = body[: cap - 3].rstrip() + "..."
    return "\n  ".join(line.rstrip() for line in body.splitlines())


def _result_text(body: Any) -> str:
    if isinstance(body, str):
        return body
    if isinstance(body, list):
        return "\n".join(
            str(b.get("text"))
            for b in body
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        )
    return ""


@dataclass
class TurnFindings:
    """Ordered record of what a turn saw and said, fed one stream step at a time."""

    entries: list[str] = field(default_factory=list)
    tool_calls: dict[str, str] = field(default_factory=dict)
    tool_result_count: int = 0
    last_text_entry_index: int | None = None
    # Bodies of this turn's `record_correction` results ONLY, unscrubbed (an id and a status,
    # no secrets), so claim_gate can check a claimed correction_id against what the tool really
    # returned. Not capped by turn length: a long turn cannot push the one real result out.
    correction_results: list[str] = field(default_factory=list)
    # Same, for a claimed focus_id: bodies of `queue_curiosity_focus` results AND `curiosity`
    # results (kind=focus lists real focus ids, and run items carry extra.focus), so Orion
    # reporting a focus it read back is not marked unverified.
    focus_results: list[str] = field(default_factory=list)
    # tool_use id -> bare tool name, so the lists above match on the tool itself, never on a
    # string that only appears in some other tool's arguments.
    tool_names: dict[str, str] = field(default_factory=dict)

    def observe(self, step: Any) -> None:
        if not isinstance(step, dict):
            return
        raw = _raw(step)
        rtype = str(raw.get("type") or "")
        if rtype not in ("assistant", "user"):
            return
        message = raw.get("message") if isinstance(raw.get("message"), dict) else {}
        content = message.get("content")
        if not isinstance(content, list):
            # A string-content user message is the prompt or the CLI's own
            # compaction summary -- neither is a finding of this turn.
            return
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text" and rtype == "assistant":
                text = str(block.get("text") or "").strip()
                if text:
                    self.entries.append(f"- Orion noted: {_keep_lines(text, _TEXT_CAP)}")
                    self.last_text_entry_index = len(self.entries) - 1
            elif btype == "tool_use":
                name = str(block.get("name") or "tool")
                args = block.get("input")
                arg_str = ""
                if isinstance(args, dict) and args:
                    arg_str = _one_line(
                        scrub_secrets(json.dumps(args, default=str, ensure_ascii=False)), _TOOL_ARGS_CAP
                    )
                tool_id = str(block.get("id") or "")
                if tool_id:
                    self.tool_calls[tool_id] = f"{name} {arg_str}".strip()
                    self.tool_names[tool_id] = name.rsplit("__", 1)[-1]
            elif btype == "tool_result":
                body = _result_text(block.get("content")).strip()
                call = self.tool_calls.get(str(block.get("tool_use_id") or ""), "tool")
                err = " (error)" if block.get("is_error") else ""
                if not body:
                    body = "(empty result)"
                self.tool_result_count += 1
                tool = self.tool_names.get(str(block.get("tool_use_id") or ""), "")
                if tool == "record_correction" and len(self.correction_results) < _CORRECTION_RESULTS_MAX:
                    self.correction_results.append(body[:_CORRECTION_RESULT_CAP])
                if tool in ("queue_curiosity_focus", "curiosity") and len(self.focus_results) < _CORRECTION_RESULTS_MAX:
                    # A curiosity list is up to ~12k chars and the id may sit anywhere in it.
                    self.focus_results.append(body[:_FOCUS_RESULT_CAP])
                self.entries.append(
                    f"- {call}{err} returned: {_one_line(scrub_secrets(body), _TOOL_RESULT_CAP)}"
                )

    def has_findings(self) -> bool:
        return bool(self.entries)

    def drop_trailing_text_call(self) -> None:
        """Cut a tool call written as text out of the latest note (the turn's final answer).

        That call never ran; its raw syntax is not a finding and must not reach the user. Prose
        before it stays. A note that was only the call is removed, so a turn whose only step was
        the call has no findings."""
        idx = self.last_text_entry_index
        if idx is None or idx >= len(self.entries):
            return
        entry = self.entries[idx]
        cut = entry.find("<tool_call>")
        if cut < 0:
            return
        kept = entry[:cut].rstrip()
        if kept == "- Orion noted:":
            del self.entries[idx]
            self.last_text_entry_index = None
        else:
            self.entries[idx] = kept


def build_cut_short_draft(
    *,
    error_code: str,
    step_count: int,
    findings: TurnFindings,
    last_text: str = "",
    char_budget: int = DEFAULT_FINDINGS_CHAR_BUDGET,
) -> str:
    """Plainly-marked draft from the turn's own findings; "" when it has none.

    Returning "" for a turn with no findings is deliberate: the caller then
    treats the motor as failed rather than shipping a marker with nothing
    behind it.
    """
    if not findings.has_findings():
        return ""
    reason = _REASON_TEXT.get(str(error_code or "").strip(), "the motor stopped it")
    last = str(last_text or "").strip()
    append_last = len(last) > _TEXT_CAP
    entries = list(findings.entries)
    idx = findings.last_text_entry_index
    if (
        append_last
        and idx is not None
        and " ".join(entries[idx].split()).startswith("- Orion noted: " + " ".join(last[:80].split()))
    ):
        # The full text is appended below; drop its truncated copy from the list.
        entries.pop(idx)
    kept: list[str] = []
    used = 0
    for entry in reversed(entries):
        if kept and used + len(entry) + 1 > char_budget:
            break
        kept.append(entry)
        used += len(entry) + 1
    kept.reverse()
    omitted = len(entries) - len(kept)
    lines = [
        CUT_SHORT_MARKER,
        (
            f"This turn was stopped after {step_count} steps because {reason} "
            f"({error_code}), before Orion wrote a conclusion. What follows is what the turn "
            f"actually recorded ({findings.tool_result_count} tool results), in order. "
            "None of it has been synthesized into an answer."
        ),
        "",
    ]
    if omitted:
        lines.append(f"({omitted} earlier entries omitted for length.)")
    lines.extend(kept)
    if append_last:
        # The findings list caps each note; a long in-progress write-up is the
        # closest thing to a conclusion the turn has, so keep it whole (bounded).
        tail = last if len(last) <= _LAST_TEXT_CAP else last[: _LAST_TEXT_CAP - 3].rstrip() + "..."
        lines += ["", "The last thing Orion was writing when it was stopped:", "", tail]
    return "\n".join(lines)


def ensure_cut_short_marked(final_text: str | None) -> str | None:
    """Re-attach the marker if finalize/repair rewrote it away."""
    if not final_text or _MARKER_RE.match(final_text):
        return final_text
    return f"{CUT_SHORT_MARKER}\n{final_text}"
