"""Read bounded discussion windows from chat_history_log (Postgres via SQLAlchemy)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, List, Sequence

from orion.schemas.carried import noted_reply
from orion.regulation.chat_asker import JUNIPER, ORION, chat_asker
from orion.schemas.discussion_window import (
    DiscussionWindowRequestV1,
    DiscussionWindowResultV1,
    DiscussionWindowTurnV1,
)

logger = logging.getLogger("orion.discussion_window.sql_fetch")

# Break contiguity when adjacent turns are farther apart than this (seconds).
_DEFAULT_CONTIGUITY_MAX_GAP_SEC = 5400


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _trim_contiguous_suffix(
    rows: Sequence[dict[str, Any]],
    *,
    max_gap_sec: int = _DEFAULT_CONTIGUITY_MAX_GAP_SEC,
    max_turns: int,
) -> List[dict[str, Any]]:
    """
    Rows must be sorted ascending by created_at.
    Keep the most recent contiguous cluster: walk backward from the last row
    while each gap to the previous row is <= max_gap_sec.
    """
    if not rows:
        return []
    cluster: List[dict[str, Any]] = [rows[-1]]
    for i in range(len(rows) - 2, -1, -1):
        cur = rows[i]["created_at"]
        nxt = rows[i + 1]["created_at"]
        if not isinstance(cur, datetime):
            cur = datetime.fromisoformat(str(cur))
        if not isinstance(nxt, datetime):
            nxt = datetime.fromisoformat(str(nxt))
        cur = _ensure_utc(cur)
        nxt = _ensure_utc(nxt)
        gap = (nxt - cur).total_seconds()
        if gap > max_gap_sec:
            break
        cluster.append(rows[i])
    cluster.reverse()
    if len(cluster) > max_turns:
        cluster = cluster[-max_turns:]
    return cluster


def sql_row_limit(max_turns: int) -> int:
    """Rows to read for `max_turns` kept turns.

    Headroom (2x, floor 500) covers rows dropped afterwards by
    require_prompt_and_response; ceiling 10000 bounds one read.
    """
    return min(10_000, max(500, 2 * int(max_turns)))


def _named_prompt(row: dict[str, Any]) -> str:
    """The prompt as every digest and journal reads it. Juniper's own is unchanged; anybody else's says so in the text."""
    prompt, asker = str(row.get("prompt") or ""), chat_asker(row)
    if asker == JUNIPER or not prompt.strip():
        return prompt
    return "(Orion spoke first)" if asker == ORION else f"({asker} said this) {prompt}"


def _format_transcript(turns: List[DiscussionWindowTurnV1]) -> str:
    lines: List[str] = []
    for t in turns:
        ts = _ensure_utc(t.created_at).strftime("%Y-%m-%d %H:%M:%S UTC")
        src = (t.source or "").strip()
        corr = (t.correlation_id or "").strip()
        head = f"[{ts}]"
        if src:
            head += f" source={src}"
        if corr:
            head += f" correlation_id={corr}"
        lines.append(f"{head}\nUser: {t.prompt.strip()}\nAssistant: {t.response.strip()}\n")
    return "\n".join(lines).strip()


def select_turns(
    filtered: Sequence[dict[str, Any]],
    *,
    contiguous_suffix_only: bool,
    max_turns: int,
) -> tuple[List[dict[str, Any]], str]:
    """Pick which time-bounded, prompt/response-filtered rows to return.

    `filtered` must already be sorted ascending by created_at. When
    `contiguous_suffix_only` is True (the default, for "catch me up on the
    current session" consumers), stop at the first gap wider than the
    contiguity threshold so an idle period doesn't resurrect an older,
    disconnected conversation. When False (for "everything in this time
    window" consumers), a gap doesn't matter — just take the most recent
    `max_turns` rows.
    """
    if contiguous_suffix_only:
        return _trim_contiguous_suffix(filtered, max_turns=max_turns), "time_bound_then_contiguous_suffix"
    return (list(filtered[-max_turns:]) if max_turns > 0 else []), "time_bound_recent_n"


def fetch_discussion_window(database_url: str, request: DiscussionWindowRequestV1) -> DiscussionWindowResultV1:
    from sqlalchemy import create_engine, text

    end = request.end_time_utc or datetime.now(timezone.utc)
    end = _ensure_utc(end)
    start = end - timedelta(seconds=int(request.lookback_seconds))

    sql = text(
        """
        SELECT created_at, source, user_id, correlation_id, prompt, response, speaker, speaker_basis, door,
               client_meta->'carried' AS carried
        FROM chat_history_log
        WHERE created_at >= :start_ts AND created_at <= :end_ts
          AND (:user_id IS NULL OR user_id = :user_id)
          AND (:source IS NULL OR source = :source)
        ORDER BY created_at DESC
        LIMIT :row_limit
        """
    )
    params = {
        "start_ts": start,
        "end_ts": end,
        "user_id": request.user_id,
        "source": request.source,
        "row_limit": sql_row_limit(request.max_turns),
    }

    engine = create_engine(database_url, pool_pre_ping=True)
    raw_rows: List[dict[str, Any]] = []
    try:
        with engine.connect() as conn:
            result = conn.execute(sql, params)
            for row in result.mappings():
                raw_rows.append(dict(row))
    except Exception as exc:
        logger.exception("discussion_window_sql_failed: %s", exc)
        raise
    # Newest-first so a row cap drops the OLDEST rows (the old ASC + LIMIT 500
    # kept the oldest 500 and then took the newest max_turns of those, silently
    # losing the end of a busy window); back to ascending for everything below.
    raw_rows.reverse()

    filtered: List[dict[str, Any]] = []
    for r in raw_rows:
        p = str(r.get("prompt") or "").strip()
        resp = str(r.get("response") or "").strip()
        if request.require_prompt_and_response and (not p or not resp):
            continue
        filtered.append(r)

    clustered, selection_strategy = select_turns(
        filtered,
        contiguous_suffix_only=request.contiguous_suffix_only,
        max_turns=request.max_turns,
    )
    turns: List[DiscussionWindowTurnV1] = []
    for r in clustered:
        ca = r.get("created_at")
        if isinstance(ca, datetime):
            cat = _ensure_utc(ca)
        else:
            cat = _ensure_utc(datetime.fromisoformat(str(ca)))
        turns.append(
            DiscussionWindowTurnV1(
                created_at=cat,
                source=str(r.get("source") or "") or None,
                user_id=str(r.get("user_id") or "") or None,
                correlation_id=str(r.get("correlation_id") or "") or None,
                prompt=_named_prompt(r),
                response=noted_reply(r),
            )
        )

    w_start = start
    w_end = end
    if turns:
        w_start = turns[0].created_at
        w_end = turns[-1].created_at

    transcript = _format_transcript(turns)
    return DiscussionWindowResultV1(
        window_start_utc=w_start,
        window_end_utc=w_end,
        turn_count=len(turns),
        source=request.source,
        user_id=request.user_id,
        turns=turns,
        transcript_text=transcript,
        selection_strategy=selection_strategy,
    )
