"""Words for a picture Orion asked for during a turn.

The dig queues the run. This module only builds the notice: the same words go to
chat and to email, after the picture run has ended and the turn's quotes are
ready (or two hours after the run ended). It does not send mail and it does not
call diffusion.

Notify does not dedupe (issue #5386). The caller commits an attempt mark before
it calls notify, and treats a timeout as "may have sent".
"""
from __future__ import annotations

import html
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5
from zoneinfo import ZoneInfo

from orion.regulation.chat_asker import JUNIPER, ORION
from orion.schemas.dream_carry import clip_image_prompt
from orion.schemas.notify import NotificationAttachment, NotificationRequest

MAX_ASKS_PER_TURN = 1
MAX_ASKS_PER_DENVER_DAY = 6
NOTICE_WAIT = timedelta(hours=2)
QUOTE_MAX_CHARS = 2000
POLL_SEC = 20
DENVER = ZoneInfo("America/Denver")
DISPATCH_PREFIX = "turn-paint:"
EVENT_KIND = "orion.paint.ready"
CUT_LINE = "(cut at 2000 characters)"
LOCK_ID = 87221018

TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "cancelled", "abandoned"})
_NOTIFICATION_NS = uuid5(NAMESPACE_URL, "orion.paint.ready")


def clip_prompt(text: str) -> str:
    """The same 45-word clip the dream painter uses, then the brief's character cap."""
    clipped = clip_image_prompt(text or "").strip()
    if len(clipped) > 1000:
        clipped = clipped[:1000].rstrip()
    return clipped


def dispatch_id_for(turn_id: str) -> str:
    return f"{DISPATCH_PREFIX}{turn_id}"


def paint_notification_id(run_id: str) -> UUID:
    """One id per picture run. Chat history uses this so it does not overwrite the turn row."""
    return uuid5(_NOTIFICATION_NS, f"orion.paint.ready:{run_id}")


def denver_day(when: datetime) -> datetime.date:
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone(DENVER).date()


def clip_quote(text: str | None) -> tuple[str, bool]:
    raw = (text or "").strip()
    if not raw:
        return "not stored yet", False
    if len(raw) <= QUOTE_MAX_CHARS:
        return raw, False
    return raw[:QUOTE_MAX_CHARS], True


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


def notice_lines(
    *,
    turn_id: str,
    prompt: str,
    quote: dict[str, Any],
    decision: str,
    caption: str | None,
    failure_reason: str | None,
    file_path: str | None,
) -> list[str]:
    """The words chat and email share. A failure does not present a picture."""
    lines = [f"correlation id: {turn_id}"]
    if decision == "unfinished":
        lines.append("the turn had not finished")
    if not quote.get("has_chat_row"):
        lines.append("there was no chat row for this turn")
        workflow = (quote.get("workflow") or "").strip()
        if workflow:
            lines.append(f"workflow: {workflow}")
    asker = quote.get("asker") or JUNIPER
    asked, cut_j = ("(spoke first)", False) if asker == ORION else clip_quote(quote.get("prompt"))
    orion, cut_o = clip_quote(quote.get("response"))
    lines.append(f"{asker}: {asked}")
    if cut_j:
        lines.append(CUT_LINE)
    lines.append(f"Orion: {orion}")
    if cut_o:
        lines.append(CUT_LINE)
    lines.append(f"prompt: {prompt}")
    seen = (caption or "").strip()
    if seen:
        lines.append(f"seen: {seen}")
        lines.append(f"file: {file_path}" if file_path else "file: the file was missing")
    else:
        lines.append(f"failed: {(failure_reason or '').strip() or 'no picture'}")
    return lines


def chat_body(text: str, attachment_sha: str | None) -> str:
    if attachment_sha:
        return text + f"\n\n![painted](/api/chat/attachments/{attachment_sha})"
    return text


def email_subject(turn_id: str) -> str:
    return f"Orion painted {turn_id[:8]}"


def _html(text: str, content_id: str | None) -> str:
    body = (
        '<pre style="white-space:pre-wrap;font-family:Georgia,serif">'
        f"{html.escape(text)}</pre>"
    )
    if content_id:
        body += f'<p><img src="cid:{content_id}" alt="painted"></p>'
    return body


def build_email(
    *,
    run_id: str,
    turn_id: str,
    text: str,
    jpeg: bytes | None,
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
        body_html=_html(text, content_id),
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
    reason = visual.get("reason") or payload.get("error") or status or "no picture"
    reason = str(reason).strip() or "no picture"
    if status == "completed":
        reason = "no picture"
    return {"caption": None, "file_sha256": None, "failure_reason": reason[:500], "run_ended_at": finished}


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
