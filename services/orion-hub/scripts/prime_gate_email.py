"""The words of a gate email (scripts/prime_gate.py; design docs/superpowers/specs/2026-12-23-prime-gate-and-email-design.md).

Pure. Two voices, kept apart: what Orion wrote stands in a quoted block that says so, whole. Every other line is written here, from
stored facts, in the third person. Nothing here writes "I".
"""

from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Any, Mapping, Optional, Sequence
from uuid import UUID

from orion.prime import gate
from orion.prime.found import NO_LINE, cut
from orion.schemas.notify import NotificationRequest
from orion.schemas.prime_gate import PROMISE, PURSUIT, PURSUIT_ASK

EVENT_KIND = "prime_gate"
SUBJECT_MAX = 80
# The steps "starting" and "working" are the run accepted and the run on the GPU (manual_migration_prime_gate_v3_found_and_gpu.sql).
PREFIX = {"starting": "Orion (queued)", "waiting": "Orion (waiting)", "working": "Orion (starting)", "needs_juniper": "Orion (needs you)",
          "did_not_work": "Orion (did not work)", "done": "Orion (done)", "message": "Orion"}
_WHAT = {
    "turn_promise": "a promise Orion made", "project_step": "a step in one of Orion's projects",
    "project_choice": "choosing what project to work on", "chore": "a GitHub issue", "letter_chore": "a fix from a daily letter",
    "letter_verify": "a check that a fix from a daily letter works", "attention_win": "something that won Orion's attention",
    "own_choice": "something Orion chose to follow up"}

# What a run is called where Hub shows what is running.
_DOING = {
    "turn_promise": "Carrying out a promise", "project_step": "Working on a project", "project_choice": "Choosing what project to work on",
    "chore": "Working on a GitHub issue", "letter_chore": "Fixing something from a daily letter",
    "letter_verify": "Checking a fix from a daily letter", "attention_win": "Following up what won Orion's attention",
    "own_choice": "Following up something Orion chose"}
RUN_NAME_MAX = 140

Row = Mapping[str, Any]
# (heading or None, text, whether it is quoted)
Part = tuple[Optional[str], str, bool]


def _one_line(text: Any) -> str:
    return " ".join(gate.clean(text).split())


def _unconfirmed(row: Row) -> bool:
    return row.get("state") == "not_confirmed"


def run_name(row: Row) -> str:
    """What a run is and what it is about, for the pages that show what runs."""
    doing = "Following a question" if row.get("kind") == "curiosity_now" else _DOING.get(str(row.get("source")), "Carrying out something Orion took on")
    about = _one_line(row.get("concern_name")) or _one_line(row.get("question")) or _one_line(row.get("subject"))
    return cut(f"{doing}: {about}" if about else doing, RUN_NAME_MAX)


def title(row: Row, step: str) -> str:
    said = (_one_line(row.get("subject")) or _one_line(row.get("concern_name")) or _one_line(row.get("question"))
            or _WHAT.get(str(row.get("source")), "a curiosity run" if row.get("kind") == "curiosity_now" else "a message"))
    prefix = PREFIX[step]
    if row.get("kind") == PURSUIT:
        prefix = "Orion (took something up)"
    elif row.get("kind") == PURSUIT_ASK:
        prefix, said = "Orion (a question)", _one_line(row.get("question")) or said
    if row.get("kind") == PROMISE:
        prefix = "Orion (a promise)"  # a promise let go of is not a failure
    elif step == "did_not_work":
        prefix = "Orion (not confirmed)" if _unconfirmed(row) else "Orion (lost track)" if row.get("state") == "lost" else prefix
    return f"{prefix}: {said if len(said) <= SUBJECT_MAX else said[:SUBJECT_MAX - 3].rstrip() + '...'}"


def _what(row: Row) -> str:
    if row.get("kind") == "curiosity_now":
        return "a curiosity run"
    what = _WHAT.get(str(row.get("source")), "something Orion took on")
    number = str(row.get("event_ref") or "").rsplit(":", 1)[-1]
    return f"GitHub issue #{number}" if row.get("source") == "chore" and number.isdigit() else what


def _found_part(row: Row) -> Optional[Part]:
    said = gate.clean(row.get("found"))
    if not said:
        return None
    if said.startswith(NO_LINE):
        return ("Orion wrote no one-line finding. The reply begins", said.removeprefix(NO_LINE), True)
    return ("What Orion found, in their words", said, True)


def _facts(row: Row, step: str) -> list[Part]:
    what, state = _what(row), row.get("state")
    began = f"It was accepted {gate.denver(row['started_at'])}." if row.get("started_at") else ""
    out: list[Part] = []
    if step == "message":
        return []
    if step == "starting":
        if began:
            out.append((None, f"This is queued: {what}. {began} It waits for the GPU. Another email says when it has it.", False))
        elif row.get("kind") == "curiosity_now":
            out.append((None, f"Orion is trying to start this: {what}. Hub handed it over and has no receipt yet, so it may already be on its way. "
                              f"Orion decided it {gate.denver(row['decided_at'])}.", False))
        else:
            out.append((None, f"Orion is trying to start this: {what}. The run has not been accepted yet. The order is sent again until it is. "
                              f"Orion decided it {gate.denver(row['decided_at'])}.", False))
    elif step == "working":
        out.append((None, f"Orion is starting this now: {what}. {began} It got the GPU {gate.denver(row['gpu_at'])}.", False))
    elif step == "done":
        out.append((None, f"This is done: {what}. {began}".strip(), False))
        out.append(_found_part(row) or (None, "The run left no finding in its own words.", False))
        if row.get("reason"):
            out.append(("What was recorded about how it ended", str(row["reason"]), True))
        return out
    elif step == "waiting":
        out.append((None, f"This is waiting: {what}. It has waited since {gate.denver(row['decided_at'])}.", False))
        if began:
            out.append((None, f"It has started since. {began}", False))
        elif state == "waiting":
            out.append(("What it waits for", str(row.get("reason") or "not recorded"), False))
    elif step == "needs_juniper":
        out.append((None, f"A run Orion started has ended and needs something from Juniper: {what}. {began}".strip(), False))
        out.append(("What the run's reply says it needs, in Orion's words", str(row.get("ask") or ""), True))
        if row.get("door_fact"):
            out.append((None, str(row["door_fact"]), False))
        found = _found_part(row)
        return [*out, found] if found else out
    else:
        how = ("ran to its end and may have worked, but its reply was not confirmed as saved" if _unconfirmed(row)
               else "is lost: how it ended is not known" if state == "lost" else "did not work")
        out.append((None, f"This {how}: {what}. {began}".strip(), False))
        out.append(("What was recorded about how it ended", str(row.get("reason") or "nothing"), True))
        found = _found_part(row)
        return [*out, found] if found else out
    if state not in ("waiting", "starting"):
        out.append((None, f"It has ended since then. Its state now: {str(state).replace('_', ' ')}.", False))
    return out


def _promise_parts(row: Row) -> list[Part]:
    out: list[Part] = [(None, f"A promise Orion made to you is no longer on the list of what Orion holds, and no record says it was kept. It left {gate.denver(row['decided_at'])}.", False)]
    if _one_line(row.get("concern_name")):
        out.append(("The promise, from Orion's record", _one_line(row["concern_name"]), True))
    why = gate.clean(row.get("why"))
    if why:
        out.append(("Orion's reason for letting it go", why, True))
    out.append(("What was recorded about how it left", gate.clean(row.get("reason")) or "nothing", True))
    out.append((None, "If it still matters to you, you can say so in chat. Orion may promise it again, or not.", False))
    return out


def _pursuit_parts(row: Row) -> list[Part]:
    about, why = _one_line(row.get("concern_name")), gate.clean(row.get("why"))
    at = gate.denver(row["decided_at"])
    if row.get("kind") == PURSUIT:
        return [(None, f"Orion opened a pursuit {at}: something they mean to go on with over later turns.", False), ("What it is, in Orion's words", about, True),
                ("Orion's reason", why, True),
                (None, "Nothing is asked of you. The card \"Orion's pursuits\" in Hub shows its trail, and you can stop it there, with a reason.", False)]
    return [(None, f"Orion asked you something {at}, on the trail of a pursuit.", False), ("The question, in Orion's words", gate.clean(row.get("question")), True),
            ("Orion's reason for asking", why, True), ("The pursuit it is about, in Orion's words", about, True),
            (None, "You can answer in chat, or not. This pursuit asks you nothing else until you have, and no reminder follows.", False)]


def _parts(row: Row, step: str) -> list[Part]:
    if row.get("kind") == PROMISE:
        return _promise_parts(row)
    if row.get("kind") in (PURSUIT, PURSUIT_ASK):
        return _pursuit_parts(row)
    out = _facts(row, step)
    words = gate.clean(row.get("to_juniper"))
    why = gate.clean(row.get("why"))
    first = step in ("starting", "waiting", "working", "message")
    if words:
        out.append(("Orion wrote" if first else "What Orion wrote when it began", words, True))
    elif why:
        out.append(("Orion wrote, as the reason" if first else "Orion's reason when it began", why, True))
    else:
        out.append((None, "Orion gave no reason.", False))
    if gate.clean(row.get("question")):
        out.append(("The question, in Orion's words", gate.clean(row["question"]), True))
    if _one_line(row.get("concern_name")) and step != "message":
        out.append(("What it is about, in Orion's words", _one_line(row["concern_name"]), True))
    return out


def _links(base: str, row: Row, step: str) -> list[tuple[str, str]]:
    if not base:
        return []
    page = f"{base}/prime/gate/{row['gate_id']}"
    stop = [("Stop this", f"{page}#stop")] if step in ("starting", "waiting", "working") and row.get("ended_at") is None else []
    return [("The record", page), *stop, ("Reply in chat", f"{base}/")]


FOOTER = ("The quoted parts are Orion's own words, or a run's own record. Hub's code wrote the rest. Nothing reads replies to this "
          "email. {links}")
_LINKS = "The links work on Juniper's private network only."
_NO_LINKS = "Hub has no public address set, so there are no links."


def _footer(base: str) -> str:
    return FOOTER.format(links=_LINKS if base else _NO_LINKS)


def _doubt_lines(doubts: Sequence[str]) -> list[str]:
    return [f"Hub could not confirm that this earlier notice reached you: {_one_line(d)}." for d in doubts]


def _text(parts: Sequence[Part], links: Sequence[tuple[str, str]]) -> str:
    lines = []
    for heading, text, quoted in parts:
        block = [f"{heading}:"] if heading else []
        block += [f"> {line}" for line in text.splitlines()] if quoted else [text]
        lines.append("\n".join(block))
    if links:
        lines.append("\n".join(f"{name}: {url}" for name, url in links))
    return "\n\n".join(lines)


def _html(parts: Sequence[Part], links: Sequence[tuple[str, str]]) -> str:
    out = []
    for heading, text, quoted in parts:
        if heading:
            out.append(f'<p style="margin:16px 0 4px;color:#555">{escape(heading)}:</p>')
        out.append(f'<blockquote style="margin:0 0 12px;padding:4px 12px;border-left:3px solid #999;white-space:pre-wrap">{escape(text)}</blockquote>'
                   if quoted else f'<p style="margin:0 0 12px">{escape(text)}</p>')
    if links:
        out.append("<p>" + " &middot; ".join(f'<a href="{escape(url, quote=True)}">{escape(name)}</a>' for name, url in links) + "</p>")
    return "\n".join(out)


def _request(notification_id: UUID, subject: str, text: str, html: str, *, base: str, doubts: Sequence[str], context: dict[str, Any]) -> NotificationRequest:
    notes = _doubt_lines(doubts)
    tail = [*notes, _footer(base)]
    return NotificationRequest(
        notification_id=notification_id, source_service="orion-hub", event_kind=EVENT_KIND, severity="info", title=subject,
        body_text="\n\n".join([text, "--", *tail]) + "\n",
        body_html=('<div style="font-family:sans-serif;max-width:640px;line-height:1.45">' + html + "<hr>"
                   + "".join(f'<p style="color:#555;font-size:13px">{escape(line)}</p>' for line in tail) + "</div>"),
        context=context, tags=["prime_gate"], recipient_group="juniper_primary", channels_requested=["email"])


def build(row: Row, step: str, *, notification_id: UUID, base: str, doubts: Sequence[str] = ()) -> NotificationRequest:
    parts, links = _parts(row, step), _links(base, row, step)
    return _request(notification_id, title(row, step), _text(parts, links), _html(parts, links), base=base, doubts=doubts,
                    context={"gate_id": row["gate_id"], "step": step})


def build_combined(rows: Sequence[tuple[Row, str]], *, notification_id: UUID, base: str, doubts: Sequence[str] = ()) -> NotificationRequest:
    """Everything that was held back after more than EMAILS_PER_HOUR in one hour, whole, in one email."""
    head = (f"More than {gate.EMAILS_PER_HOUR} of these emails went out within one hour, which should not happen, so Hub held the "
            f"next {len(rows)} and sends them as one.")
    texts, htmls = [head], [f"<p>{escape(head)}</p>"]
    for row, step in rows:
        parts, links, name = _parts(row, step), _links(base, row, step), title(row, step)
        texts.append(f"== {name} ==\n\n{_text(parts, links)}")
        htmls.append(f'<h3 style="margin:24px 0 8px">{escape(name)}</h3>\n{_html(parts, links)}')
    return _request(notification_id, f"Orion: {len(rows)} notices in one email", "\n\n".join(texts), "\n".join(htmls), base=base,
                    doubts=doubts, context={"gate_ids": [f"{row['gate_id']}:{step}" for row, step in rows]})


__all__ = ["EVENT_KIND", "PREFIX", "RUN_NAME_MAX", "SUBJECT_MAX", "build", "build_combined", "run_name", "title"]
