"""Rebuild a websocket's conversation history from persisted chat turns.

WHY THIS EXISTS (confirmed live 2026-08-14, and it cost a real conversation):

Orion's conversational continuity lives entirely in the per-connection
``history`` list in ``websocket_handler.websocket_endpoint`` — appended on each
turn, trimmed to ``HUB_CONTEXT_TURNS`` pairs, and handed to the unified turn via
``cortex_request_builder.build_continuity_messages``. That function has no
fallback: given an empty history it returns only the current user prompt.

The list is in-memory and scoped to the websocket. A browser tab holds one
socket open indefinitely (verified: a single ``WebSocket accepted`` across a
3-hour window), so continuity silently depended on *tab lifetime*. Leave the tab
open for days and Orion remembers days. Restart Hub — a deploy, a rebuild, a
crash — and every accumulated turn is gone with no way back, because nothing
ever read ``chat_history_log`` on the way in.

That is exactly what happened: a Hub rebuild mid-conversation wiped a long
discussion, and the next turns had no thread to follow. Orion read as
"lobotomized" — it answered "What's on your mind?" to a direct follow-up, then
reached into long-term memory and surfaced an unrelated old conversation,
because with no recent context it had to invent a referent.

The rows were never lost; only the in-memory copy was. This module reads them
back at connect time so a restart stops costing the thread.

Restore-only by design: it fills a history that is still empty, and never
touches one with live turns in it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional

from orion.schemas.carried import CARRIED_KEY
from orion.schemas.said import SPEAKER_ORION, speaker_is_juniper_sql

logger = logging.getLogger("orion-hub.history_rehydrate")

# Rows that belong in a thread of Juniper's: hers, Orion's own (a car clock line), and old rows that name nobody.
_HER_THREAD_SQL = f"({speaker_is_juniper_sql()} OR speaker = '{SPEAKER_ORION}')"
# The game page gives a player who has not said they are Juniper a session of their own (static/js/retro-panel.js).
_GUEST_SESSION_PREFIX = "retro-guest-"

# How much of her message a late reply quotes to say which one it answers.
ANSWERS_MAX_CHARS = 100

# Content that is never conversation, regardless of how it got persisted.
_ERROR_PREFIXES = ("[error", "error:", "traceback (most recent call last)")


def _is_error_shaped(text: str) -> bool:
    """True for a persisted plumbing failure rather than something Orion said.

    A 400 from the LLM host has reached chat_history_log as a normal assistant
    row before (2026-08-14). Replaying that back into context would teach Orion
    it once said an HTTP error out loud.
    """
    return str(text or "").strip().lower().startswith(_ERROR_PREFIXES)


def rows_to_history_messages(
    rows: Iterable[Mapping[str, Any]],
    *,
    max_turns: int,
) -> List[Dict[str, str]]:
    """Convert oldest-first chat rows into ``history`` messages.

    Each row holds a prompt/response pair, and Hub writes prompt-only and
    response-only rows separately, so both halves are unpacked independently and
    empty halves dropped. Result is capped at ``2 * max_turns`` messages to match
    the trim in the websocket loop, keeping the NEWEST ones.
    """
    messages: List[Dict[str, str]] = []
    for row in rows:
        prompt = str(row.get("prompt") or "").strip()
        response = str(row.get("response") or "").strip()
        # chat_history_log.created_at: server_default now() on the row's
        # first insert (orion-sql-writer models/chat_history_log.py), a naive
        # timestamp in the DB's Etc/UTC zone. One time per row, so both
        # halves of a turn share it. Absent -> no "ts" key, never invented.
        ts = _row_ts(row.get("created_at"))
        extra = {"ts": ts} if ts else {}
        if row.get("correlation_id"):
            extra["turn_id"] = str(row["correlation_id"])    # which turn the line is of (merge_live_lines)
        # A clock line stores its instruction in the prompt half only on rows
        # written before this skip. turn_origin=car_clock is Orion speaking,
        # not Juniper. Keep the reply. Drop the instruction.
        origin = str(row.get("turn_origin") or "").strip()
        if prompt and origin != "car_clock":
            messages.append({"role": "user", "content": prompt, **extra, **_carried(row)})
        if response and not _is_error_shaped(response):
            messages.append({"role": "assistant", "content": response, **extra})

    limit = max(0, int(max_turns)) * 2
    if limit and len(messages) > limit:
        messages = messages[-limit:]
    return messages


def append_live_assistant_reply(
    history: List[Dict[str, Any]],
    text: Optional[str],
    *,
    ts: Optional[str] = None,
    answering: Optional[Dict[str, Any]] = None,
) -> bool:
    """Append Orion's delivered reply to a live connection ``history``.

    Same shape and same filter as a rehydrated assistant message, so a reply
    reads identically whether it came from this socket or from
    ``chat_history_log`` after a reconnect: blank and error-shaped text is
    dropped, and ``ts`` (when Hub delivered it, UTC ISO-8601) rides along for
    the harness RECENT CONVERSATION block. Returns whether it appended.

    Why it exists (2026-10-16): the unified orion/agent lane in
    ``websocket_handler.websocket_endpoint`` appended Juniper's message, ran
    the turn and ``continue``d -- it never appended Orion's reply and never
    trimmed. Within one open tab Orion saw Juniper's messages back to back
    with none of their own replies, and the list grew for the tab's lifetime.

    Which text: the unified lane passes the ``final`` frame's
    ``llm_response`` -- what the browser rendered, and the same
    ``run.final_text`` the orchestrator persists to ``chat_history_log``, so a
    reconnect restores the same words. A cut-short turn already carries
    ``[Cut short - not a finished answer.]`` in that text (finalize chain plus
    the governor's ``ensure_cut_short_marked`` backstop). A ``turn_error``
    ``partial_draft`` is never passed here: it is never persisted either.

    Deliberate asymmetry: when a turn yields no final reply, Juniper's message
    stays in the live list (she did say it, and a "try again?" follow-up only
    makes sense with it), although rehydrate would not restore it -- the
    orchestrator persists the user row only alongside a final reply.

    ``answering`` is her message this reply is for. Turns on different compute
    lanes run at once, so a reply can land after other messages. When it does not
    sit right under its own message, it carries ``answers``: how that message starts.
    """
    content = str(text or "").strip()
    if not content or _is_error_shaped(content):
        return False
    entry: Dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "ts": ts or datetime.now(timezone.utc).isoformat(),
    }
    if (answering or {}).get("turn_id"):
        entry["turn_id"] = str(answering["turn_id"])
    if answering is not None and not (history and history[-1] is answering):
        asked = " ".join(str(answering.get("content") or "").split())
        if asked:
            entry["answers"] = asked if len(asked) <= ANSWERS_MAX_CHARS else asked[: ANSWERS_MAX_CHARS - 1] + "…"
    history.append(entry)
    return True


def trim_history_window(history: List[Dict[str, Any]], max_turns: Any) -> None:
    """Bound a live ``history`` in place to the newest ``max_turns`` pairs.

    Keeps the system priming message at index 0 (when present) plus the last
    ``2 * max_turns`` messages -- the same window ``rows_to_history_messages``
    restores and ``build_continuity_messages`` sends. ``max_turns`` below 1 (or
    unparsable) is floored to 1 pair: the old inline trim sliced
    ``history[-0:]`` for 0, re-adding the whole list instead of bounding it.
    In place, because the websocket loop holds this exact list object.
    """
    try:
        pairs = int(max_turns)
    except (TypeError, ValueError):
        pairs = 1
    keep = 2 * max(1, pairs)
    head = 1 if history and str(history[0].get("role") or "") == "system" else 0
    if len(history) - head > keep:
        history[head:] = history[-keep:]


def _carried(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Other people's words she brought with this message (orion/schemas/carried.py). build_continuity_messages shows them."""
    return {CARRIED_KEY: row[CARRIED_KEY]} if row.get(CARRIED_KEY) else {}


def _row_ts(value: Any) -> Optional[str]:
    """ISO-8601 UTC string for a chat_history_log.created_at value."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def fetch_recent_rows(
    session_id: str,
    *,
    max_turns: int,
    max_age_hours: float,
    exclude_correlation_id: str = "",
) -> List[Dict[str, Any]]:
    """Recent persisted turns for ``session_id``, oldest first.

    Excludes endogenous-outreach rows: those are Orion speaking unprompted, not
    conversation Juniper had, and replaying them as dialogue would misrepresent
    the thread. Also excludes room_claude rows: those are Claude speaking in
    the three-way room (see room_claude_relay.py's _publish_history), tagged
    via client_meta.room_claude -- without this exclusion Claude's own past
    replies come back labeled plain "assistant" and get fed into Orion's own
    continuity context as if Orion had said them. Bounded by age so a session
    id reused after a long gap does not resurrect a stale conversation.

    Another speaker's rows never come back into a thread of Juniper's. A game guest's
    session is the guest's own thread, so there they do.
    """
    uri = os.getenv("POSTGRES_URI", "").strip()
    if not uri or not str(session_id or "").strip():
        return []
    from sqlalchemy import create_engine, text

    # Over-fetch: rows can contribute 0, 1, or 2 messages, so a LIMIT of
    # max_turns could return fewer messages than the window allows.
    row_limit = max(1, int(max_turns) * 2)

    params = {
        "sid": str(session_id),
        "max_age_secs": float(max_age_hours) * 3600.0,
        "lim": row_limit,
        "exclude_corr": str(exclude_correlation_id or ""),
    }
    whose = "true" if str(session_id).startswith(_GUEST_SESSION_PREFIX) else _HER_THREAD_SQL
    # turn_origin lets a clock line's instruction stay out of the user half.
    # Before the migration the column is absent: retry without it, and every
    # prompt is still a user line (no clock rows exist yet).
    sql_with_origin = f"""
                        SELECT prompt, response, created_at, turn_origin, correlation_id, client_meta->'carried' AS carried FROM chat_history_log
                        WHERE session_id = :sid
                          AND created_at >= now() - make_interval(secs => :max_age_secs)
                          AND coalesce(client_meta->>'unsolicited', '') <> 'true'
                          AND coalesce(client_meta->>'room_claude', '') = ''
                          AND {whose}
                          AND (:exclude_corr = '' OR coalesce(correlation_id, '') <> :exclude_corr)
                        ORDER BY created_at DESC
                        LIMIT :lim
                        """
    sql_without_origin = f"""
                        SELECT prompt, response, created_at, correlation_id, client_meta->'carried' AS carried FROM chat_history_log
                        WHERE session_id = :sid
                          -- secs, not hours: make_interval's hours arg is int,
                          -- so a float max_age_hours raises UndefinedFunction.
                          -- secs is double precision and takes it directly.
                          AND created_at >= now() - make_interval(secs => :max_age_secs)
                          AND coalesce(client_meta->>'unsolicited', '') <> 'true'
                          AND coalesce(client_meta->>'room_claude', '') = ''
                          AND {whose}
                          AND (:exclude_corr = '' OR coalesce(correlation_id, '') <> :exclude_corr)
                        ORDER BY created_at DESC
                        LIMIT :lim
                        """

    def _read(conn, sql: str):
        return conn.execute(text(sql), params).mappings().all()

    engine = create_engine(uri, pool_pre_ping=True)
    try:
        with engine.connect() as conn:
            try:
                rows = _read(conn, sql_with_origin)
            except Exception as exc:
                if "turn_origin" not in str(exc):
                    raise
                rows = _read(conn, sql_without_origin)
    finally:
        engine.dispose()

    return [dict(r) for r in reversed(list(rows))]  # oldest first


def fetch_exchange_rows(stored_ids: Iterable[str], *, max_turns: int, exclude_correlation_id: str = "",
                        only_session: str = "") -> List[Dict[str, Any]]:
    """The newest chat rows one person said, over every session, oldest first: the exchanges they were part of
    (orion/common_ground/fence.py their_lines). By ``speaker`` only: a row that names nobody is not theirs."""
    uri = os.getenv("POSTGRES_URI", "").strip()
    ids = sorted({str(i) for i in stored_ids if str(i or "").strip()})
    if not uri or not ids or max_turns <= 0:
        return []
    from scripts.pg_engine import module_engine
    from sqlalchemy import text

    # One cached pool for this reader (scripts.pg_engine), never one per turn.
    with module_engine(__name__ + ".exchanges", uri).connect() as conn:
        rows = conn.execute(text(
            "SELECT prompt, response, created_at, speaker, speaker_basis, door, correlation_id FROM chat_history_log WHERE speaker = ANY(:ids) "
            "AND coalesce(client_meta->>'unsolicited', '') <> 'true' AND coalesce(client_meta->>'room_claude', '') = '' "
            "AND (:exclude_corr = '' OR coalesce(correlation_id, '') <> :exclude_corr) "
            "AND (:only_session = '' OR session_id = :only_session) ORDER BY created_at DESC LIMIT :lim"
        ), {"ids": ids, "exclude_corr": str(exclude_correlation_id or ""), "only_session": str(only_session or ""), "lim": int(max_turns)}).mappings().all()
    return [dict(r) for r in reversed(list(rows)) if not _is_error_shaped(str(r["response"] or ""))]


# -- Side exchanges with Claude (open question 11, 2026-11-12) ---------------------
#
# Juniper: "Orion is welcome to see them, just don't want to clutter things with
# too much chatter at this point." So Orion gets her @claude side conversations
# as ONE compact, labelled block, never as dialogue it should answer:
#
# - role "system", so it never reads as Juniper speaking to Orion and never
#   counts as a user turn (history_is_empty ignores it, the websocket loop's
#   reply logic never sees it as a prompt);
# - only the newest HUB_HISTORY_SIDE_EXCHANGE_MAX exchanges, each side trimmed
#   to HUB_HISTORY_SIDE_EXCHANGE_TRIM_CHARS (live 2026-11-12: 18 Claude replies
#   ever, median ~240 characters, largest 1,281; one in the last 30 days);
# - placed at its own time in the restored list, so the RECENT CONVERSATION
#   block's gap markers stay in order.
#
# The rows themselves stay out of memory: orion-sql-writer's
# _memory_turn_initiator returns None for any room_claude row.

SIDE_EXCHANGE_HEADER = "Side conversation, Juniper \u2194 Claude (you were not asked to reply):"


def _trim(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    if limit > 0 and len(text) > limit:
        return text[:limit].rstrip() + " \u2026"
    return text


def render_side_exchange_block(
    rows: Iterable[Mapping[str, Any]], *, trim_chars: int
) -> Optional[Dict[str, str]]:
    """Oldest-first room_claude rows -> one system message, or None when empty."""
    import json

    lines: List[str] = []
    newest_ts: Optional[str] = None
    for row in rows:
        meta = row.get("client_meta")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except Exception:  # noqa: BLE001
                meta = {}
        rc = (meta or {}).get("room_claude") if isinstance(meta, dict) else None
        rc = rc if isinstance(rc, dict) else {}
        reply = str(row.get("response") or "").strip()
        if not reply or _is_error_shaped(reply):
            continue
        asked = str(rc.get("prompt") or "").strip()
        who = str(rc.get("invited_by") or "Juniper").strip() or "Juniper"
        if asked:
            lines.append(f"  {who} \u2192 Claude: {_trim(asked, trim_chars)}")
        lines.append(f"  Claude: {_trim(reply, trim_chars)}")
        newest_ts = _row_ts(row.get("created_at")) or newest_ts
    if not lines:
        return None
    block: Dict[str, str] = {
        "role": "system",
        "content": "\n".join([SIDE_EXCHANGE_HEADER, *lines]),
        # build_continuity_messages drops it for every lane but the unified turn.
        "kind": "side_exchange",
    }
    if newest_ts:
        block["ts"] = newest_ts
    return block


def fetch_side_exchange_rows(
    session_id: str,
    *,
    limit: int,
    max_age_hours: float,
) -> List[Dict[str, Any]]:
    """The newest ``limit`` room_claude rows for ``session_id``, oldest first."""
    uri = os.getenv("POSTGRES_URI", "").strip()
    if not uri or not str(session_id or "").strip() or limit <= 0:
        return []
    from sqlalchemy import text

    from scripts.pg_engine import module_engine

    # One cached pool for this reader (scripts.pg_engine), never one per reconnect.
    engine = module_engine(__name__ + ".side_exchange", uri)
    with engine.connect() as conn:
        rows = (
            conn.execute(
                text(
                    """
                    SELECT response, created_at, client_meta FROM chat_history_log
                    WHERE session_id = :sid
                      AND created_at >= now() - make_interval(secs => :max_age_secs)
                      AND coalesce(client_meta->>'room_claude', '') <> ''
                      AND coalesce(response, '') <> ''
                    ORDER BY created_at DESC
                    LIMIT :lim
                    """
                ),
                {"sid": str(session_id), "max_age_secs": float(max_age_hours) * 3600.0, "lim": int(limit)},
            )
            .mappings()
            .all()
        )
    return [dict(r) for r in reversed(list(rows))]


def _parse_ts(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def insert_by_time(messages: List[Dict[str, Any]], block: Dict[str, Any]) -> None:
    """Insert ``block`` after every message at or before its ``ts`` (in place).

    Never at index 0 of a non-empty list: the websocket loop's trim treats a
    leading system message as the persona priming and would keep it forever."""
    ts = _parse_ts(block.get("ts"))
    at = len(messages)
    if ts is not None:
        for i, msg in enumerate(messages):
            other = _parse_ts(msg.get("ts"))
            if other is not None and other > ts:
                at = i
                break
    if messages and at == 0:
        at = 1
    messages.insert(at, block)


def _is_same_line(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    if a.get("role") != b.get("role"):
        return False
    if a.get("turn_id") and b.get("turn_id"):    # the same words can be said twice
        return a["turn_id"] == b["turn_id"]
    return str(a.get("content") or "").strip() == str(b.get("content") or "").strip()


def merge_live_lines(history: List[Dict[str, Any]], lines: Iterable[Dict[str, Any]], *, own: bool = False) -> None:
    """Add to ``history`` (in place, by time) the user and assistant ``lines`` that it does not have.

    A turn's row is saved a moment after its reply, and one that failed is never saved: the lines that a connection
    still holds are the only copy. ``own``: these are the connection's own objects, which its running turns hold on to,
    so they also take the place of their saved copies."""
    free = [i for i, item in enumerate(history) if item.get("role") in ("user", "assistant")]
    missing: List[Dict[str, Any]] = []
    for line in reversed([item for item in lines if item.get("role") in ("user", "assistant")]):
        twin = next((i for i in reversed(free) if _is_same_line(history[i], line)), None)
        if twin is None:
            missing.append(line)
            continue
        free.remove(twin)
        if own:
            history[twin] = line
    for line in reversed(missing):
        insert_by_time(history, line)


# -- Cross-chat blend (docs/superpowers/specs/2026-12-13-hub-cross-chat-blend-design.md) --
#
# Juniper chats from two browsers: the laptop and the phone. Each holds its own
# ``orion_sid``, so each connection's in-memory ``history`` is one browser only.
# Saturday 2026-12-12 she said "hia" on the laptop at 01:24 UTC; the turn read
# the laptop's comma thread from Friday and never saw the longer conversation
# she'd had on the phone that morning (phone session rows sat in
# chat_history_log the whole time). Connect-time restore cannot fix that: an
# open tab never re-runs it. The lookup belongs on the turn she sends.
#
# So: when she sends a message, this reads recent rows from her OTHER browser
# sessions -- one query, newest 2 * HUB_CONTEXT_TURNS rows across them, inside
# the same 48h window and the same row exclusions as fetch_recent_rows -- and
# returns them marked ``other_chat: True``. The caller blends them into a COPY
# for that turn only; the connection's own ``history`` list is never touched,
# so nothing re-persists phone rows as laptop rows and a reconnect still
# restores one browser. Behind HUB_HISTORY_ALL_CHATS_ENABLED, on since 2026-12-13.

# One pattern, two uses: compiled for the Python-side predicate and passed as
# the ``~`` operand of the other-session read. Written twice it can drift, and
# the SQL copy is the one that decides what enters the blend. POSIX ARE and
# Python agree on this shape (anchored, fixed-length hex groups).
_BROWSER_UUID_PATTERN = (
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_BROWSER_UUID_RE = re.compile(_BROWSER_UUID_PATTERN)


def is_browser_session_id(session_id: Any) -> bool:
    """True for a browser-generated ``orion_sid`` (a uuid4), False otherwise.

    An allowlist of shape, not a denylist of names: named sessions like
    ``orion_outreach``, ``consult-*`` and ``retro-guest-page-*`` are not her
    side of the chat, and the next named session cannot be missed by a list of
    names. Browser tabs generate uuids (app.js's ``orion_sid``), so only uuid
    shapes can be another one of her browsers. Not a person boundary -- see
    missing question 4 in the design doc: any uuid on this table inside the
    window is inside the blend.
    """
    return bool(_BROWSER_UUID_RE.match(str(session_id or "").strip()))


def fetch_other_chat_rows(
    session_id: str,
    *,
    row_limit: int,
    max_age_hours: float,
    statement_timeout_ms: int = 3000,
) -> List[Dict[str, Any]]:
    """Recent persisted turns from OTHER browser-uuid sessions, oldest first.

    One statement (never one read per session id), over every browser-uuid
    session except this tab's own, inside ``max_age_hours``, newest
    ``row_limit`` rows across all of them -- not per session. Same row
    exclusions as ``fetch_recent_rows``: no unsolicited rows, no room_claude
    rows, and nobody's lines but hers and Orion's. No source filter: in the last 30 days 394 rows have a null source,
    301 of them inside uuid sessions (of 537 uuid rows total), so requiring a
    source would hide most of her other browser's lines. A statement timeout bounds the query; on
    timeout (or any failure) this raises and the caller treats the blend as
    failed, so the tab keeps its own lines.

    Rows carry ``session_id`` so the blend can mark every line from a session
    other than this tab's as ``other_chat``.
    """
    uri = os.getenv("POSTGRES_URI", "").strip()
    if not uri or not str(session_id or "").strip():
        return []
    if int(row_limit) <= 0:
        return []
    from sqlalchemy import text

    from scripts.pg_engine import module_engine

    # One cached pool for this reader (scripts.pg_engine), never one per turn.
    engine = module_engine(__name__ + ".other_chats", uri)
    with engine.connect() as conn:
        # The timeout is set on this connection's transaction only
        # (SET LOCAL): the pool is shared, and a statement_timeout leaking
        # onto other readers would change their behavior.
        conn.exec_driver_sql(f"SET LOCAL statement_timeout = {int(statement_timeout_ms)}")
        rows = (
            conn.execute(
                text(
                    f"""
                    SELECT prompt, response, created_at, session_id, client_meta->'carried' AS carried FROM chat_history_log
                    WHERE session_id <> :sid
                      -- uuid shape only: her other browsers. Named sessions
                      -- (orion_outreach, consult-, retro-guest-page-*) stay out.
                      AND session_id ~ :uuid_pattern
                      -- secs, not hours: make_interval's hours arg is int, so a
                      -- float max_age_hours raises UndefinedFunction (same as
                      -- fetch_recent_rows above).
                      AND created_at >= now() - make_interval(secs => :max_age_secs)
                      AND coalesce(client_meta->>'unsolicited', '') <> 'true'
                      AND coalesce(client_meta->>'room_claude', '') = ''
                      AND {_HER_THREAD_SQL}
                    ORDER BY created_at DESC
                    LIMIT :lim
                    """
                ),
                {
                    "sid": str(session_id),
                    # Same pattern object the Python predicate uses, so the two
                    # cannot drift.
                    "uuid_pattern": _BROWSER_UUID_PATTERN,
                    "max_age_secs": float(max_age_hours) * 3600.0,
                    "lim": int(row_limit),
                },
            )
            .mappings()
            .all()
        )
    return [dict(r) for r in reversed(list(rows))]  # oldest first


def blend_other_chats(
    history: List[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    *,
    session_id: str,
    max_turns: int,
) -> List[Dict[str, Any]]:
    """Return a NEW list: this tab's lines plus other-chat lines, in time order.

    Never mutates ``history`` — the websocket loop holds that exact list
    (trim_history_window shortens it, append_live_assistant_reply extends it,
    and publish_chat_turn writes THIS turn under THIS session id). Phone lines
    must not join it: a later walk could store them as laptop rows, and a
    reconnect would restore two browsers where one is honest.

    Every line unpacked from a row whose session_id differs from this tab's
    gets ``other_chat: True`` — her line AND Orion's reply on that row. Lines
    already in ``history`` (this session's live list, or its thin restore) are
    never re-added: the read excludes this session id rather than matching
    time plus text, because the tab stamps its own clocks and they do not
    match ``created_at``.

    Order is by parsed instant, never by timestamp text (``Z`` and ``+00:00``
    are one instant). A leading system line is pinned at index 0 first, the
    same way ``trim_history_window`` keeps it — it has no ``ts``, so sorting
    alone would move it to the end. Among the chat lines a line with no
    timestamp stays after every timed line, in arrival order — so the message
    she just sent (the Hub page's HTTP fallback posts it untimed) remains
    last. After the unpack the merged list keeps the newest ``2 * max_turns``
    chat lines under that pinned head; the harness cap (HARNESS_RECENT_TURNS_MAX) still cuts that
    further downstream.
    """
    own = str(session_id or "").strip()
    blended: List[Dict[str, Any]] = [dict(item) for item in history if isinstance(item, dict)]

    # Pin the system priming line before sorting. It carries no ``ts``, so the
    # untimed bucket would put it after every timed line, and the websocket
    # list always starts with it. That is not cosmetic: turn_orchestrator
    # removes her current message from the recent-conversation block only when
    # the last continuity item IS that message, so a system line landing last
    # makes her message render twice and ends the block on the personality
    # summary. Same index-0 rule as trim_history_window's ``head``.
    head: List[Dict[str, Any]] = []
    if blended and str(blended[0].get("role") or "") == "system":
        head = [blended[0]]
        blended = blended[1:]

    for row in rows:
        if not isinstance(row, Mapping):
            continue
        sid = str(row.get("session_id") or "").strip()
        if sid == own:
            continue  # this tab's own rows are already the live list
        if not is_browser_session_id(sid):
            # The read filters on shape; this keeps a named session out even
            # if the SQL filter ever changes. Only uuid tabs can be blended.
            continue
        ts = _row_ts(row.get("created_at"))
        extra = {"ts": ts} if ts else {}
        for msg in (
            {"role": "user", "content": str(row.get("prompt") or "").strip(), **extra, **_carried(row)},
            {
                "role": "assistant",
                "content": str(row.get("response") or "").strip(),
                **extra,
            },
        ):
            if not msg["content"] or _is_error_shaped(msg["content"]):
                continue
            msg["other_chat"] = True
            blended.append(msg)

    def _sort_key(pair: tuple[int, Dict[str, Any]]) -> tuple[int, datetime, int]:
        idx, msg = pair
        ts = _parse_ts(msg.get("ts"))
        if ts is None:
            # Untimed: after every timed line, arrival order preserved. The
            # Hub page's HTTP fallback posts the current message untimed, so
            # this is what keeps it last.
            return (1, datetime.max.replace(tzinfo=timezone.utc), idx)
        return (0, ts, idx)

    ordered = sorted(enumerate(blended), key=_sort_key)
    blended = [msg for _, msg in ordered]

    limit = max(0, int(max_turns)) * 2
    if limit and len(blended) > limit:
        blended = blended[-limit:]  # newest kept, same rule as rows_to_history_messages
    return head + blended


async def blend_history_with_other_chats(
    history: List[Dict[str, Any]],
    *,
    session_id: Optional[str],
    max_turns: int,
    max_age_hours: float,
    enabled: bool = False,
    correlation_id: str = "",
) -> List[Dict[str, Any]]:
    """The turn-time cross-chat blend: a NEW list with her other browser's
    recent lines merged in, or ``history`` unchanged.

    Called on the turn she sends — after her message is on the tab's list,
    before ``build_continuity_messages`` — on both the websocket and the HTTP
    path, including when the tab's list was already restored (an open tab is
    the case this exists for). Connect-time restore stays one session.
    Only a browser-uuid session asks. A named session returns the tab's own
    lines and does not read.

    Best-effort at every step like rehydrate_history: a failed read, a timeout,
    or an unparsable row leaves the tab's own lines and never raises into the
    turn. Success logs one line with the correlation id, this session id, and
    how many other-chat messages were added; that log is Hub stdout, not proof
    of the words (the words are in cockpit_turn_sighting).

    Returns a new list when blending, never a mutated ``history``.
    """
    own = str(session_id or "").strip()
    if not enabled or not own:
        return history
    # The shape allowlist decides which rows are read. It also decides who
    # may ask. A turn under orion_journal, orion_outreach, consult-*, or a
    # guest page id would otherwise pull her laptop and phone lines into
    # that turn. Only a browser-uuid session blends.
    if not is_browser_session_id(own):
        logger.info(
            "history_blend_skipped corr=%s session=%s reason=not_browser_uuid",
            correlation_id,
            own,
        )
        return history
    try:
        rows = await asyncio.to_thread(
            fetch_other_chat_rows,
            own,
            row_limit=max(1, int(max_turns) * 2),
            max_age_hours=float(max_age_hours),
        )
    except Exception as exc:  # noqa: BLE001 -- a failed blend must never cost the turn
        logger.warning(
            "history_blend_fetch_failed corr=%s session=%s err=%s", correlation_id, own, exc
        )
        return history
    if not rows:
        # Enabled and found nothing must be distinguishable from never having
        # run: with the flag on, this is the only line that says the read
        # happened. POSTGRES_URI unset also lands here (the fetch returns []).
        logger.info("history_blend_no_rows corr=%s session=%s", correlation_id, own)
        return history

    try:
        blended = blend_other_chats(list(history), rows, session_id=own, max_turns=max_turns)
    except Exception as exc:  # noqa: BLE001 -- a malformed row costs the blend, not the turn
        logger.warning(
            "history_blend_merge_failed corr=%s session=%s rows=%d err=%s",
            correlation_id,
            own,
            len(rows),
            exc,
        )
        return history
    added = sum(1 for m in blended if isinstance(m, dict) and m.get("other_chat"))
    if not added:
        return history
    logger.info(
        "history_blended corr=%s session=%s other_chat_messages=%d rows=%d max_turns=%d max_age_hours=%s",
        correlation_id,
        own,
        added,
        len(rows),
        max_turns,
        max_age_hours,
    )
    return blended


def history_is_empty(history: Optional[List[Dict[str, Any]]]) -> bool:
    """True when ``history`` holds no real turns yet (system priming only)."""
    if not isinstance(history, list):
        return False
    return not any(
        isinstance(item, dict) and str(item.get("role") or "").lower() in {"user", "assistant"}
        for item in history
    )


async def rehydrate_history(
    history: List[Dict[str, Any]],
    *,
    session_id: Optional[str],
    max_turns: int,
    max_age_hours: float,
    enabled: bool = True,
    side_exchange_max: int = 0,
    side_exchange_trim_chars: int = 300,
    exclude_correlation_id: str = "",
) -> int:
    """Fill an empty ``history`` in place from persisted turns.

    ``side_exchange_max`` > 0 also restores the newest side exchanges with
    Claude as one labelled system block (see SIDE_EXCHANGE_HEADER).
    ``exclude_correlation_id`` leaves out that turn's own row (a durable chat turn re-run).

    Returns the number of messages restored (0 when skipped or on any failure).
    Best-effort at every step: a rehydrate failure must never break a
    connection, so the worst case is the pre-existing behaviour of starting
    cold.

    Mutates in place (``history[1:1] = ...``) because the websocket loop holds
    this exact list object for the connection's lifetime; rebinding would leave
    it appending to an orphan.
    """
    if not enabled or not str(session_id or "").strip():
        return 0
    if not history_is_empty(history):
        # Live turns already present: never stomp a real conversation.
        return 0

    import asyncio

    try:
        rows = await asyncio.to_thread(
            fetch_recent_rows,
            str(session_id),
            max_turns=max_turns,
            max_age_hours=max_age_hours,
            **({"exclude_correlation_id": exclude_correlation_id} if exclude_correlation_id else {}),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("history_rehydrate_fetch_failed session=%s err=%s", session_id, exc)
        return 0

    messages = rows_to_history_messages(rows, max_turns=max_turns)

    # Only alongside a restored conversation: a history holding just the
    # block still reads as empty, so a second session_hello would add it again.
    if side_exchange_max > 0 and messages:
        try:
            side_rows = await asyncio.to_thread(
                fetch_side_exchange_rows,
                str(session_id),
                limit=int(side_exchange_max),
                max_age_hours=max_age_hours,
            )
            block = render_side_exchange_block(side_rows, trim_chars=int(side_exchange_trim_chars))
            if block is not None:
                insert_by_time(messages, block)
        except Exception as exc:  # noqa: BLE001 -- the side view must never cost the real history
            logger.warning("history_rehydrate_side_exchange_failed session=%s err=%s", session_id, exc)

    if not messages:
        return 0

    # Insert after the system priming message, preserving it at index 0.
    insert_at = 1 if history and str(history[0].get("role") or "") == "system" else 0
    history[insert_at:insert_at] = messages

    logger.info(
        "history_rehydrated session=%s messages=%d rows=%d max_turns=%d max_age_hours=%s",
        session_id,
        len(messages),
        len(rows),
        max_turns,
        max_age_hours,
    )
    return len(messages)
