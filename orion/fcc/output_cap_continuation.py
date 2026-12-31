"""Stitch an FCC answer back together when the CLI's output cap split it.

When one model response hits ``CLAUDE_CODE_MAX_OUTPUT_TOKENS`` the Claude Code
CLI does not fail the turn. It sends the model a fixed user message
("Output token limit hit. Resume directly ...") and the model writes the rest
of its answer in a NEW assistant message. The CLI's ``result`` event, and every
"last assistant text wins" reader in this repo, then holds only that last
piece. The head of the answer is silently dropped.

Live evidence (2026-10-31, reading stage-2 turn ``c5df42da``): three responses
of 16384 output tokens each; the second ended with 3,876 chars of the JSON
answer, the third carried the last 7,993 chars. The harness draft was the
tail alone, starting mid-string (``0.047, arithmetic on ...``), so
``parse_json_object`` failed. Reproduced against the real CLI (2.1.316) with a
fake Messages server: stream-json carried ``stop_reason: null`` on both
assistant events, the resume message as a plain ``user`` event, and
``result`` = the tail only. So the resume message is the one reliable marker.

Rule: a text piece followed by the resume message is a HEAD; the next assistant
text continues it. Any other user event (a tool result, a nudge) ends the
continuation: the earlier piece was mid-work prose, not the answer.

One exception, for a turn that writes one long answer (``long_answer``: Orion's day
letter): the CLI compacted right after the cut. The model then looks up
where it stopped (tool calls) and writes the rest, so the head is set aside, not
dropped, and joined when the next piece opens mid-sentence after a head that
stopped mid-sentence. Live 2026-12-21 (Orion's day letter, session 26004ae9): the
first 13,455 characters ended "...I'd had two dreams, glass", 15 tool calls
followed, and the stored letter began "corridors and missed timeouts". When the next
piece neither continues nor restarts the head, ``lost_head`` says so: the draft is half
an answer. Other turns drop the head as before; theirs may be mid-work prose.

A next piece that opens the way the head opened is a rewrite from the
top, not a continuation, and replaces the head (the model often ignores
"resume directly": 9 of the 23 cut JSON answers in the governor's transcripts,
2026-10-20..31; the other 14 continued mid-string).
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from orion.core.redact import redact_secrets
from orion.fcc.context_budget import is_cli_error_line, is_compact_summary_draft, is_provider_error_envelope

#: Fixed opening of the CLI's output-cap recovery message (Claude Code 2.1.x).
OUTPUT_CAP_RESUME_PREFIX = "Output token limit hit."


def _raw(event: Any) -> Optional[dict]:
    if not isinstance(event, dict):
        return None
    inner = event.get("raw")
    return inner if isinstance(inner, dict) else event


def _message(raw: dict) -> dict:
    message = raw.get("message")
    return message if isinstance(message, dict) else {}


def _text_of(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        b["text"] for b in content
        if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
    )


def is_output_cap_resume_event(event: Any) -> bool:
    """True for the CLI's synthetic 'Output token limit hit' user message."""
    raw = _raw(event)
    if raw is None or raw.get("type") != "user":
        return False
    return _text_of(_message(raw)).lstrip().startswith(OUTPUT_CAP_RESUME_PREFIX)


#: A continuation that opens with the same characters the answer opened with is a
#: rewrite from the top, not a continuation (a real cut lands mid-answer).
RESTART_PREFIX_CHARS = 32
#: How far into the new piece the head's opening may sit (a lead-in line or fence).
RESTART_SEARCH_CHARS = 200
#: A set-aside piece shorter than this is a lead-in ("Let me read the day first."), not half an answer.
LOST_HEAD_MIN_CHARS = 400
_FENCE_OPEN = re.compile(r"^\s*```[a-zA-Z]*\s*")
#: A fence opener line at the very top of a continuation piece (the line break is eaten too).
#: Requires a language tag: a bare ``` at the top of a continuation is usually the
#: answer's own CLOSING fence (the cut landed just before it), never strip that.
_FENCE_REOPEN = re.compile(r"^\s*```[a-zA-Z]+[ \t]*\r?\n")


def _drop_reopened_fence(head: str, piece: str) -> str:
    """``piece`` without a fence opener at its top when ``head`` is still inside its own fence.

    Live 2026-11-02 (reading a17a5397): the cut landed mid-string ("N GPUs at ") and the
    next piece opened "```json\\nspeed to one switch...", which put a fence inside a JSON
    string and failed the reading.
    """
    if head.count("```") % 2 == 1:
        return _FENCE_REOPEN.sub("", piece, count=1)
    return piece


def _opening(text: str) -> str:
    return _FENCE_OPEN.sub("", text, count=1).lstrip()


def _is_complete_json_object(text: str) -> bool:
    body = _opening(text)
    body = re.sub(r"\s*```\s*$", "", body)
    try:
        return isinstance(json.loads(body), dict)
    except ValueError:
        return False


def _is_restart(head: str, tail: str) -> bool:
    """True when ``tail`` is the whole answer written again, not its continuation."""
    if _is_complete_json_object(tail):
        return True
    a, b = _opening(head), _opening(tail)
    k = min(RESTART_PREFIX_CHARS, len(a))
    return k >= 8 and a[:k] in b[: RESTART_SEARCH_CHARS + k]


def _continues_mid_sentence(head: str, piece: str) -> bool:
    """True when ``head`` stops inside a sentence and ``piece`` opens inside one."""
    end, start = head.rstrip()[-1:], piece.lstrip()[:1]
    return (end.isalnum() or end in ",;-–—(") and start.islower()


class OutputCapStitcher:
    """Feed every stream event to ``observe``; pass the draft through ``stitch``."""

    def __init__(self, *, long_answer: bool = False) -> None:
        self._long_answer = long_answer
        self._head = ""
        #: A head that a CLI compaction came after: joined only to a piece that continues it.
        self._set_aside = ""
        #: Earlier set-aside heads that nothing continued before the next one was cut.
        self._dropped: list[str] = []
        self._cur_id: Optional[str] = None
        self._cur_text = ""
        #: How many output-cap continuations this turn stitched (telemetry).
        self.continuations = 0

    def observe(self, event: Any) -> None:
        raw = _raw(event)
        if raw is None:
            return
        etype = raw.get("type")
        if etype == "assistant":
            message = _message(raw)
            text = _text_of(message)
            msg_id = message.get("id")
            msg_id = str(msg_id) if msg_id else None
            if msg_id is None or msg_id != self._cur_id:
                # A new response. The CLI emits one assistant event per content
                # block, so a thinking block and its text block share an id.
                self._cur_id = msg_id
                self._cur_text = text
            else:
                self._cur_text += text
        elif etype == "user":
            if is_output_cap_resume_event(raw):
                # A middle piece can re-open the fence too (cleaned before it joins the head,
                # or the parity check would turn off for the pieces after it).
                if self._joins_set_aside(self._cur_text):
                    self._head = self._join_set_aside(self._cur_text)
                    self._set_aside = ""
                else:
                    self._head += _drop_reopened_fence(self._head, self._cur_text)
                self.continuations += 1
            else:
                if self._long_answer and self._head.strip() and is_compact_summary_draft(_text_of(_message(raw))):
                    if self._set_aside:
                        self._dropped.append(self._set_aside.strip())
                    self._set_aside = self._head
                self._head = ""
            self._cur_id = None
            self._cur_text = ""

    def _joins_set_aside(self, piece: str) -> bool:
        return bool(not self._head and self._set_aside and _continues_mid_sentence(self._set_aside, piece))

    def _join_set_aside(self, piece: str) -> str:
        # The model starts again at a word here, not at the exact character of the cut, and may repeat the last one.
        head, last = self._set_aside.rstrip(), self._set_aside.split()[-1]
        if piece.split()[:1] == [last]:
            return head + piece.lstrip()[len(last):]
        return f"{head} {piece.lstrip()}"

    def lost_head(self, draft: str) -> bool:
        """True when a cut-off first half is in no part of ``draft``, and ``draft`` is not the answer written again: it
        opens as the half did (so does a joined one), or with a title. A short piece was a lead-in, not half an answer."""
        return not draft.lstrip().startswith("# ") and any(
            len(h) >= LOST_HEAD_MIN_CHARS and not _is_restart(h, draft) for h in (*self._dropped, self._set_aside.strip()))

    @property
    def head(self) -> str:
        return self._head

    def stitch(self, text: str) -> str:
        """Prepend the cut-off head(s) to the final piece of the answer.

        ``text`` is the caller's stripped draft. When it is the current
        response's own text, the raw (unstripped) piece is used instead: the
        cut can land mid-word or mid-string and the model is told to "pick up
        mid-thought", so a stripped leading space would glue two words. The
        caller re-applies its own secret redaction to the stitched result.
        """
        if text and self._joins_set_aside(text):
            return self._join_set_aside(text).strip()
        head = self._head.strip()
        if not head or not text or text.lstrip().startswith(head):
            return text
        raw_tail = self._cur_text
        # The raw piece keeps the leading space a mid-word cut needs. It is the
        # piece when ``text`` (stripped, redacted) is its end: a response with two
        # text blocks hands the caller only the last block.
        if raw_tail.strip() and redact_secrets(raw_tail).strip().endswith(text.strip()):
            tail = raw_tail
        else:
            tail = text
        if _is_restart(head, tail):
            # The model ignored "resume directly" and wrote the whole answer again
            # (9 of 23 cut JSON answers in the governor's transcripts, 2026-10-20..31).
            # The new piece IS the answer; gluing the old head on would break it.
            self._head = ""
            return text
        # The head is still inside the fence it opened: a fence opener at the top of
        # the continuation is the model re-fencing its output, not answer text.
        tail = _drop_reopened_fence(self._head, tail)
        return (self._head + tail).strip()

    def draft_for(self, event: Any, text: str, previous: str = "") -> str:
        """The turn's draft after ``event``, whose extracted text is ``text``.

        ``previous`` is the caller's draft before this event. Only a result
        event, or an assistant event with its own text block, carries new
        answer text. The resume message is the CLI's instruction to the model,
        never Orion's answer (the extractor reads user text blocks too): it
        yields the pieces cut off so far, or ``previous`` when the cut response
        was all thinking. A provider error is returned bare, so the caller's
        error-envelope check still sees it first.
        """
        raw = _raw(event)
        if raw is None:
            return text
        if is_output_cap_resume_event(raw):
            return self._head.strip() or previous
        etype = raw.get("type")
        if etype == "result" and (raw.get("is_error") is True
                                  or raw.get("subtype") not in (None, "success")):
            self._head = self._set_aside = ""
            return text
        if is_provider_error_envelope(text) or (
                etype == "assistant" and _message(raw).get("model") == "<synthetic>" and is_cli_error_line(text)):
            self._head = self._set_aside = ""    # the CLI's own error line is never the rest of an answer
            return text
        if etype == "result" or (etype == "assistant" and _text_of(_message(raw)).strip()):
            return self.stitch(text)
        return text
