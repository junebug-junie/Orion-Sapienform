"""Words for a picture Orion asked for during a turn.

The dig queues the run. This module only builds the notice: the same words go to
chat and to email, after the picture run has ended and the turn's reply is
stored (or two hours after the run ended). It does not send mail and it does not
call diffusion.

Notify does not dedupe (issue #5386). The caller commits an attempt mark before
it calls notify, and treats a timeout as "may have sent".
"""
from __future__ import annotations

import html
import re
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5
from zoneinfo import ZoneInfo

from orion.regulation.chat_asker import JUNIPER, ORION
from orion.schemas.notify import NotificationAttachment, NotificationRequest

MAX_ASKS_PER_TURN = 1
MAX_ASKS_PER_DENVER_DAY = 6
NOTICE_WAIT = timedelta(hours=2)
#: A message of hers up to this long names the chat, whole. A longer one is left out, not cut.
SHORT_QUOTE_CHARS = 80
POLL_SEC = 20
DENVER = ZoneInfo("America/Denver")
DISPATCH_PREFIX = "turn-paint:"
EVENT_KIND = "orion.paint.ready"
LOCK_ID = 87221018
NO_PICTURE = "no picture"

TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "cancelled", "abandoned"})
_NOTIFICATION_NS = uuid5(NAMESPACE_URL, "orion.paint.ready")


def clean_prompt(text: str) -> str:
    """Orion's words on one line, all of them. Too long is refused by ``accept_paint``, never cut."""
    return " ".join((text or "").split())


def dispatch_id_for(turn_id: str) -> str:
    return f"{DISPATCH_PREFIX}{turn_id}"


def paint_notification_id(run_id: str) -> UUID:
    """One id per picture run. Chat history uses this so it does not overwrite the turn row."""
    return uuid5(_NOTIFICATION_NS, f"orion.paint.ready:{run_id}")


def denver_day(when: datetime) -> datetime.date:
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone(DENVER).date()


def delivery_decision(
    quote: dict[str, Any], *, now: datetime, run_ended_at: datetime | None,
) -> str:
    """``send``, ``unfinished`` or ``wait``.

    Both the prompt and the reply, or a stored run artifact, send now. Otherwise
    wait until two hours after the picture run ended, then send and say the turn
    had not finished. ``run_ended_at`` is when the picture run ended, not when
    it was asked. A run that is still in progress never reaches this function.
    """
    prompt_ok = bool((quote.get("prompt") or "").strip())
    response_ok = bool((quote.get("response") or "").strip())
    if (prompt_ok and response_ok) or bool(quote.get("run_artifact_stored")):
        return "send"
    if run_ended_at is None:
        return "wait"
    ended = run_ended_at if run_ended_at.tzinfo else run_ended_at.replace(tzinfo=timezone.utc)
    current = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    if current >= ended + NOTICE_WAIT:
        return "unfinished"
    return "wait"


def _literal(text: str) -> str:
    """Words as chat markdown that shows them exactly. Ordinary sentences come back unchanged.

    Raw, ``<open>`` is stripped as an HTML tag and ``*x*`` loses its stars, so words would vanish."""
    text = re.sub(r"([\\`*\[\]<>~&]|(?<!\w)_|_(?!\w))", r"\\\1", text)
    text = re.sub(r"^(\s*)([#+=-])", r"\1\\\2", text, flags=re.M)
    return re.sub(r"^(\s*\d+)([.)])", r"\1\\\2", text, flags=re.M)


def _failure_words(reason: str | None) -> str:
    """The failure's short name, whole. Raw error text after it is left out: it can hold paths and hosts.

    Orion, PR #6126 review: their failures must not become exception dumps in an email. The table keeps the text."""
    raw = (reason or "").strip()
    name = raw.partition(":")[0].strip()
    if raw in ("", NO_PICTURE):
        return NO_PICTURE
    # Every name thought and durable-runs emit is one lowercase word with underscores. A sentence is not a name.
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,59}", name):
        return "an error (its text is kept with the picture run)"
    return name + (" (the error text is kept with the picture run)" if name != raw else "")


def _where_asked(quote: dict[str, Any]) -> str:
    """The conversation, in a few words. Her words are quoted whole or not at all, never shortened."""
    if not quote.get("has_chat_row"):
        workflow = (quote.get("workflow") or "").strip()
        return "during a turn with no saved chat" + (f" ({workflow})" if workflow else "")
    asker = quote.get("asker") or JUNIPER
    if asker == ORION:
        return "in a chat where Orion spoke first"
    if asker != JUNIPER:
        return f"during a chat with {asker[:1].lower()}{asker[1:]}"
    said = (quote.get("prompt") or "").strip()
    if said and len(said) <= SHORT_QUOTE_CHARS and "\n" not in said:
        return f'during your "{said}" chat'
    return "during your chat"


def notice_lines(
    *,
    turn_id: str,
    prompt: str,
    quote: dict[str, Any],
    decision: str,
    caption: str | None,
    failure_reason: str | None,
    file_found: bool,
    asked_at: datetime,
) -> list[str]:
    """The words chat and email share: Orion's own words for the picture, what was seen in it, and where it came from.

    Nothing here is shortened. The turn's reply is not repeated: it is already in the chat.
    A failure does not present a picture. These are plain words: ``chat_body`` makes them safe for markdown.
    """
    lines = []
    if not (caption or "").strip():
        lines.append(f"The painting failed: {_failure_words(failure_reason)}")
    elif not file_found:
        lines.append("The painting was made, but its file is missing.")
    lines.append(prompt)
    if (caption or "").strip():
        lines.append(f"Seen in the finished picture: {caption.strip()}")
    when = asked_at if asked_at.tzinfo else asked_at.replace(tzinfo=timezone.utc)
    clock = when.astimezone(DENVER).strftime("%b %-d, %-I:%M %p")
    unfinished = " That turn had not finished." if decision == "unfinished" else ""
    lines.append(f"Orion asked for this painting {_where_asked(quote)}, {clock}.{unfinished} Turn {turn_id}")
    return lines


def _alt(caption: str | None) -> str:
    """What the picture shows, as the image's alt text. Brackets would end the markdown image early."""
    words = " ".join((caption or "").split())
    return words.replace("\\", "/").replace("[", "(").replace("]", ")").replace("`", "'") or "painted"


def chat_body(text: str, attachment_sha: str | None, caption: str | None = None) -> str:
    words = _literal(text)
    if attachment_sha:
        return f"![{_alt(caption)}](/api/chat/attachments/{attachment_sha})\n\n{words}"
    return words


def email_subject(turn_id: str) -> str:
    return f"Orion painted {turn_id[:8]}"


def _html(text: str, content_id: str | None, caption: str | None = None) -> str:
    body = (
        '<pre style="white-space:pre-wrap;font-family:Georgia,serif">'
        f"{html.escape(text)}</pre>"
    )
    if content_id:
        alt = html.escape(" ".join((caption or "").split()) or "painted")
        body = f'<p><img src="cid:{content_id}" alt="{alt}"></p>' + body
    return body


def build_email(
    *,
    run_id: str,
    turn_id: str,
    text: str,
    jpeg: bytes | None,
    caption: str | None = None,
    source_service: str = "orion-hub",
) -> NotificationRequest:
    """One email. ``jpeg`` is set only for a captioned picture whose file was read."""
    notification_id = paint_notification_id(run_id)
    attachments = None
    content_id = None
    if jpeg:
        content_id = f"paint-{run_id[:24]}"
        import base64
        attachments = [NotificationAttachment(
            filename=f"{run_id[:16]}.jpg",
            content_base64=base64.b64encode(jpeg).decode("ascii"),
            mime_type="image/jpeg",
            content_id=content_id,
        )]
    return NotificationRequest(
        notification_id=notification_id,
        source_service=source_service,
        event_kind=EVENT_KIND,
        severity="info",
        title=email_subject(turn_id),
        body_text=text,
        body_md=text,
        body_html=_html(text, content_id, caption),
        context={"turn_correlation_id": turn_id, "run_id": run_id},
        tags=["orion_paint"],
        channels_requested=["email"],
        dedupe_key=f"orion_paint:{run_id}",
        correlation_id=turn_id,
        attachments=attachments,
    )


def email_mark_action(email_status: str | None, detail: str | None, *, sends: int = 1) -> str:
    """What to do with the attempt mark after notify answers.

    ``stamp`` — sent; keep the mark and set emailed_at.
    ``keep`` — timeout, skipped, an unknown reply, or a second explicit failure.
    ``clear`` — the first explicit failure that was not a timeout, so one later
    pass may try. A second explicit failure keeps the mark. Skipped stays
    marked: policy or SMTP will not change on the next tick (same choice as
    the day letter).
    """
    detail_l = (detail or "").lower()
    if "timed out" in detail_l or "timeout" in detail_l:
        return "keep"
    if email_status == "sent":
        return "stamp"
    if email_status == "failed" and sends < 2:
        return "clear"
    return "keep"


def observe_terminal(payload: dict[str, Any], now: datetime) -> dict[str, Any] | None:
    """The picture run's ending, or None while durable-runs still has it in progress.

    A missing run or an unreadable reply is not an ending: the caller keeps waiting
    rather than inventing a failure while the picture might still be coming.
    """
    if not isinstance(payload, dict) or payload.get("_missing"):
        return None
    status = str(payload.get("status") or "")
    if status not in TERMINAL_RUN_STATUSES:
        return None
    visual = payload.get("reverie_visual") if isinstance(payload.get("reverie_visual"), dict) else {}
    caption = visual.get("caption")
    caption = caption.strip() if isinstance(caption, str) else ""
    sha = visual.get("artifact_sha256")
    if not isinstance(sha, str) or len(sha) != 64:
        sha = None
    finished = _parse_time(visual.get("finished_at")) or now
    if status == "completed" and caption:
        return {"caption": caption, "file_sha256": sha, "failure_reason": None, "run_ended_at": finished}
    reason = visual.get("reason") or payload.get("error") or status or NO_PICTURE
    reason = str(reason).strip() or NO_PICTURE
    if status == "completed":
        reason = NO_PICTURE
    return {"caption": None, "file_sha256": None, "failure_reason": reason, "run_ended_at": finished}


def _parse_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def ask_decision(existing: dict[str, Any] | None, day_count: int) -> str:
    """``accept``, ``already_queued`` or ``day_cap``. A refusal is not counted."""
    if existing is not None:
        return "already_queued"
    if day_count >= MAX_ASKS_PER_DENVER_DAY:
        return "day_cap"
    return "accept"
