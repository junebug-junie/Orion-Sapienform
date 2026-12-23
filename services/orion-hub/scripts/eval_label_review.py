"""Eval label review asks: Hub spot-check of blind habit labels.

Spec: docs/superpowers/specs/2026-12-06-eval-label-review-ask-design.md
Producer zero: voice_mirror. No reply text in answer_detail or the readonly view.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional, Sequence

from orion.personality.voice_habits import (
    HABITS_BY_NAME,
    MIN_REPLY_CHARS,
    SPOT_CHECK_CLEARS,
    apply_spot_overlay,
    definition_sha,
)

EVAL_LABEL_REVIEW_KIND = "eval_label_review"
PRODUCER_VOICE_MIRROR = "voice_mirror"
MAX_REASON_CHARS = 64  # MAX_LABEL_TEXT aggregates-only rule
DEFAULT_EXPIRES_DAYS = 14

# asyncpg-shaped (same filters as check_voice_habit_labels.SQL_TEXT).
SQL_ITEM_TEXT = """
SELECT DISTINCT ON (correlation_id)
    correlation_id,
    response,
    response_identity
FROM chat_history_log
WHERE source = 'hub_orion'
  AND correlation_id = ANY($1::text[])
  AND length(response) > $2
  AND created_at >= $3::timestamptz
  AND created_at < $4::timestamptz
ORDER BY correlation_id, created_at DESC
"""

SQL_ITEM_TEXT_WITH_MODEL = """
SELECT DISTINCT ON (h.correlation_id)
    h.correlation_id,
    h.response,
    h.response_identity,
    m.served_model
FROM chat_history_log h
LEFT JOIN LATERAL (
  SELECT s.raw->>'fcc_served_model' AS served_model
  FROM cockpit_turn_sighting s
  WHERE s.correlation_id = coalesce(h.reply_turn_id, h.correlation_id)
    AND CASE WHEN s.stage = 'finalize' THEN s.raw->>'fcc_served_model' IS NOT NULL ELSE false END
  ORDER BY s.seq DESC NULLS LAST
  LIMIT 1
) m ON true
WHERE h.source = 'hub_orion'
  AND h.correlation_id = ANY($1::text[])
  AND length(h.response) > $2
  AND h.created_at >= $3::timestamptz
  AND h.created_at < $4::timestamptz
ORDER BY h.correlation_id, h.created_at DESC
"""


def source_ref(producer: str, sample_sha256: str) -> str:
    return f"{producer}:{sample_sha256}"


def parse_source_ref(ref: str) -> tuple[str, str]:
    producer, _, sample = (ref or "").partition(":")
    return producer, sample


def mint_review_token() -> str:
    return secrets.token_urlsafe(24)


def response_sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def habit_definition(habit: str) -> str:
    spec = HABITS_BY_NAME.get(habit)
    return (spec.definition if spec is not None else "") or f"Habit `{habit}`."


def build_answer_detail(
    *,
    producer: str,
    sample_sha256: str,
    habit: str,
    list_sha256: str,
    verdict: str,
    reviewed_indexes: Sequence[int],
    disagreed: Sequence[Mapping[str, Any]],
    reason: str,
    ask_id: str,
    items_fetched_at: Optional[datetime],
    submitted_at: Optional[datetime] = None,
) -> dict[str, Any]:
    submitted = submitted_at or datetime.now(timezone.utc)
    fetch_gap = None
    if items_fetched_at is not None:
        fetch_gap = max(0.0, (submitted - items_fetched_at).total_seconds())
    return {
        "producer": producer,
        "batch_id": sample_sha256,
        "habit": habit,
        "list_sha256": list_sha256,
        "verdict": verdict,
        "reviewed_indexes": list(reviewed_indexes),
        "disagreed": [
            {
                "correlation_id": d["correlation_id"],
                "index": int(d["index"]),
                **({"response_sha256": d["response_sha256"]} if d.get("response_sha256") else {}),
            }
            for d in disagreed
        ],
        "items_fetched_at": items_fetched_at.isoformat() if items_fetched_at else None,
        "submitted_at": submitted.isoformat(),
        "fetch_to_submit_sec": fetch_gap,
        "reason": (reason or "")[:MAX_REASON_CHARS],
        "by": "juniper",
        "source": f"hub eval_label_review {ask_id}",
    }


def validate_review_body(
    *,
    verdict: str,
    reviewed_indexes: Sequence[int],
    disagreed_indexes: Sequence[int],
    reason: str,
    item_indexes: Sequence[int],
) -> Optional[str]:
    """Return an error detail string, or None if ok."""
    want = sorted(int(i) for i in item_indexes)
    if verdict == "definition_rejected":
        cleaned = " ".join((reason or "").split())
        if not cleaned:
            return "reason_required"
        if len(cleaned) > MAX_REASON_CHARS:
            return "reason_too_long"
        return None
    if verdict != "reviewed":
        return "verdict_invalid"
    got = sorted(int(i) for i in reviewed_indexes)
    if got != want:
        return "reviewed_indexes_incomplete"
    bad = [int(i) for i in disagreed_indexes if int(i) not in want]
    if bad:
        return "disagreed_indexes_out_of_range"
    return None


def verdict_from_review(disagreed_indexes: Sequence[int]) -> str:
    return "corrected" if disagreed_indexes else "agreed"


def overlay_from_answer_detail(detail: Mapping[str, Any] | None) -> Optional[dict[str, Any]]:
    if not isinstance(detail, Mapping):
        return None
    habit = detail.get("habit")
    verdict = detail.get("verdict")
    list_sha = detail.get("list_sha256")
    if not isinstance(habit, str) or verdict not in (*SPOT_CHECK_CLEARS, "definition_rejected"):
        return None
    if not isinstance(list_sha, str) or len(list_sha) != 64:
        return None
    return {
        "habit": habit,
        "verdict": verdict,
        "list_sha256": list_sha,
        "by": detail.get("by"),
        "source": detail.get("source"),
    }


def merge_quality_with_ask(
    quality: Mapping[str, Any] | None,
    detail: Mapping[str, Any] | None,
    *,
    current_list_sha256: str | None,
) -> dict[str, Any]:
    return apply_spot_overlay(
        quality,
        overlay_from_answer_detail(detail),
        current_list_sha256=current_list_sha256,
    )


def resolve_overlay_freeze(
    *,
    quality: Mapping[str, Any] | None,
    habit: str,
    answered_sample: str,
    answered_list: str,
    open_sample: str | None,
    open_list: str | None,
    answered_verdict: str | None = None,
) -> Optional[str]:
    """Return the list sha to pass as current freeze, or None if the overlay must not apply.

    Fail closed when the committed quality record lacks a sample anchor. A newest
    ``definition_rejected`` ask for the matching sample always applies (so an older
    ``agreed`` cannot keep rates cleared after she rejected a later round). Otherwise
    the habit must be ``pending`` (or already-cleared with the same list). Open ask
    (same habit) must match answered sample+list when present.
    """
    if not answered_list or len(answered_list) != 64:
        return None
    if not answered_sample or len(answered_sample) != 64:
        return None
    habits = (quality or {}).get("habits") if isinstance(quality, Mapping) else None
    if not isinstance(habits, Mapping):
        return None
    rec = habits.get(habit)
    if not isinstance(rec, Mapping):
        return None
    sample = rec.get("sample") if isinstance(rec.get("sample"), Mapping) else {}
    committed_sample = str((sample or {}).get("sample_sha256") or "")
    if not committed_sample or len(committed_sample) != 64:
        return None
    if answered_sample != committed_sample:
        return None
    if answered_verdict == "definition_rejected":
        # Newest rejection wins over any older agreed clear still only on the ask rail.
        if open_list is not None and (
            not open_sample or open_sample != answered_sample or open_list != answered_list
        ):
            return None
        return answered_list
    labels = rec.get("labels") if isinstance(rec.get("labels"), Mapping) else {}
    status = (labels or {}).get("spot_check_status")
    committed_list = str((labels or {}).get("spot_list_sha256") or "")
    if status == "definition_rejected":
        return None
    if status in SPOT_CHECK_CLEARS:
        # Already committed-clear: only re-apply the same list (no silent upgrade).
        if not committed_list or len(committed_list) != 64 or committed_list != answered_list:
            return None
        if open_list is not None and (
            not open_sample or open_sample != answered_sample or open_list != answered_list
        ):
            return None
        return answered_list
    if status != "pending":
        return None
    if open_list is not None:
        if not open_sample or open_sample != answered_sample or open_list != answered_list:
            return None
        return answered_list
    if committed_list and len(committed_list) == 64:
        return answered_list if committed_list == answered_list else None
    # First clear: pending with null spot_list — freeze is the answered list after sample match.
    return answered_list



def expires_at_default(now: Optional[datetime] = None) -> datetime:
    return (now or datetime.now(timezone.utc)) + timedelta(days=DEFAULT_EXPIRES_DAYS)


def card_enrichment(state: Mapping[str, Any] | None, *, item_count: int) -> dict[str, Any]:
    state = state or {}
    return {
        "producer": state.get("producer") or PRODUCER_VOICE_MIRROR,
        "habit": state.get("habit"),
        "item_count": item_count,
        "batch_id": state.get("sample_sha256"),
        "list_sha256": state.get("list_sha256"),
    }


def open_question_line(habit: str) -> str:
    label = habit.replace("_", " ")
    if habit == "contrast_not":
        label = '", not X"'
    return f"Please check 10 voice labels for {label}"


def assert_no_reply_text(detail: Mapping[str, Any]) -> None:
    """Raise ValueError if answer_detail looks like it holds reply bodies."""
    blob = json.dumps(detail, ensure_ascii=False)
    # Heuristic: reply texts in the spot-check are long; detail fields stay short.
    for key in ("reason", "by", "source", "verdict", "habit", "producer", "batch_id", "list_sha256"):
        val = detail.get(key)
        if isinstance(val, str) and key == "reason" and len(val) > MAX_REASON_CHARS:
            raise ValueError("reason_too_long")
    if "reply_text" in detail or "response" in detail:
        raise ValueError("reply_text_forbidden")
    if len(blob) > 8000:
        raise ValueError("answer_detail_too_large")


__all__ = [
    "DEFAULT_EXPIRES_DAYS",
    "EVAL_LABEL_REVIEW_KIND",
    "MAX_REASON_CHARS",
    "MIN_REPLY_CHARS",
    "PRODUCER_VOICE_MIRROR",
    "SQL_ITEM_TEXT",
    "SQL_ITEM_TEXT_WITH_MODEL",
    "assert_no_reply_text",
    "build_answer_detail",
    "card_enrichment",
    "expires_at_default",
    "habit_definition",
    "merge_quality_with_ask",
    "mint_review_token",
    "open_question_line",
    "overlay_from_answer_detail",
    "parse_source_ref",
    "resolve_overlay_freeze",
    "response_sha256",
    "source_ref",
    "validate_review_body",
    "verdict_from_review",
    "definition_sha",
]
