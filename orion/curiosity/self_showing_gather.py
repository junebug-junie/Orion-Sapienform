"""Read-only SQL gatherer for ``self:showing:chat`` and ``self:showing:prime`` readouts.

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, part 4 (Patch 2).
The caller injects ``fetch(sql, *args)`` (asyncpg ``conn.fetch`` shape) so unit tests and Hub
run the exact same SQL. Every source is read independently: a failed read goes into
``unreadable[name]`` and the rest still render.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Mapping, Sequence

from orion.curiosity.self_now import NowCount
from orion.curiosity.self_now_gather import (
    CHAT_COUNTS_SQL,
    COUNT_WINDOW,
    EARLIER_WINDOWS,
    PRIME_COUNTS_SQL,
    TOOK_ON_COUNTS_SQL,
    _day,
    build_counts,
)
from orion.curiosity.self_showing import (
    SHOWING_CHAT_CONCEPT_ID,
    SHOWING_PRIME_CONCEPT_ID,
    SHOWING_SURFACES,
    ShowingNote,
    ShowingReadout,
)
from orion.personality.voice_mirror import VOICE_NOTE_CONCEPT_ID
from orion.prime.state import (
    CONCERN_OUTCOME_DISPLACED_PREFIX,
    CONCERN_OUTCOME_DROPPED_PREFIX,
    CONCERN_OUTCOME_FADED_PREFIX,
    CONCERN_OUTCOME_SETTLED_PREFIX,
)

logger = logging.getLogger("orion.curiosity.self_showing_gather")

Fetch = Callable[..., Awaitable[Sequence[Mapping[str, Any]]]]

# Chat stance regimes over 7-day windows, scoped to the same hub_orion chat reply population as
# CHAT_COUNTS_SQL (chat_history_log.created_at is naive UTC, so this query is bound naive).
CHAT_STANCE_COUNTS_SQL = """
SELECT floor(extract(epoch FROM ($2 - h.created_at)) / $3)::int AS w,
       count(DISTINCT h.correlation_id) FILTER (WHERE b.interaction_regime = 'relational') AS relational,
       count(DISTINCT h.correlation_id) FILTER (WHERE b.interaction_regime = 'instrumental') AS instrumental,
       count(DISTINCT h.correlation_id) FILTER (WHERE b.interaction_regime = 'minimal') AS minimal,
       count(DISTINCT h.correlation_id) FILTER (
           WHERE b.interaction_regime IS NOT NULL
             AND b.interaction_regime NOT IN ('relational', 'instrumental', 'minimal')
       ) AS other_regime,
       count(DISTINCT h.correlation_id) FILTER (WHERE b.interaction_regime IS NULL) AS unlabeled,
       (SELECT min(b2.created_at)
        FROM chat_stance_belief_log b2
        JOIN chat_history_log h2 ON coalesce(h2.reply_turn_id, h2.correlation_id) = b2.correlation_id AND h2.source = 'hub_orion'
        WHERE b2.interaction_regime IS NOT NULL) AS first_at
FROM chat_history_log h
LEFT JOIN chat_stance_belief_log b
  ON b.correlation_id = coalesce(h.reply_turn_id, h.correlation_id) AND b.interaction_regime IS NOT NULL
WHERE h.source = 'hub_orion' AND h.created_at >= $1 AND h.created_at < $2
GROUP BY 1
"""

# Prime concerns opened (held) and their outcome subsets over 7-day open-date cohorts.
# Note: INTENTION_OUTCOME_LET_GO_PREFIX ('let go:') is written on intention:% acts (prime_loop.py:_let_go_dropped), not prime_concern:% acts.
PRIME_CONCERN_COUNTS_SQL = f"""
SELECT floor(extract(epoch FROM ($2 - opened_at)) / $3)::int AS w,
       count(*) AS held,
       count(*) FILTER (WHERE outcome_note LIKE '{CONCERN_OUTCOME_SETTLED_PREFIX}%') AS settled,
       count(*) FILTER (WHERE outcome_note LIKE '{CONCERN_OUTCOME_DROPPED_PREFIX}%') AS dropped,
       count(*) FILTER (WHERE outcome_note LIKE '{CONCERN_OUTCOME_DISPLACED_PREFIX}%' OR outcome_note LIKE '{CONCERN_OUTCOME_FADED_PREFIX}%') AS displaced_or_faded,
       count(*) FILTER (
           WHERE NOT (
               coalesce(outcome_note, '') LIKE '{CONCERN_OUTCOME_SETTLED_PREFIX}%'
               OR coalesce(outcome_note, '') LIKE '{CONCERN_OUTCOME_DROPPED_PREFIX}%'
               OR coalesce(outcome_note, '') LIKE '{CONCERN_OUTCOME_DISPLACED_PREFIX}%'
               OR coalesce(outcome_note, '') LIKE '{CONCERN_OUTCOME_FADED_PREFIX}%'
           )
       ) AS other_or_open,
       (SELECT min(opened_at) FROM grammar_acts WHERE actor = 'prime' AND object_ref LIKE 'prime_concern:%') AS first_at
FROM grammar_acts
WHERE actor = 'prime' AND object_ref LIKE 'prime_concern:%'
  AND opened_at >= $1 AND opened_at < $2
GROUP BY 1
"""

# Latest voice note summary for chat showing readout (voice habits live in lived.voice because
# voice_readout never pools across models).
LATEST_VOICE_NOTE_SQL = """
SELECT version, created_at, content
FROM self_concept_history
WHERE concept_id = $1 AND created_at < $2
ORDER BY created_at DESC LIMIT 1
"""

# Newest self:showing:<surface> note per surface, for the self.now sitting (spec part 4).
SHOWING_NOTES_SQL = """
SELECT DISTINCT ON (concept_id) entry_id, concept_id, version, created_at, content
FROM self_concept_history
WHERE concept_id IN ($1, $2) AND created_at < $3
ORDER BY concept_id, created_at DESC
"""

CHAT_SHOWING_READS = (
    ("chat replies", CHAT_COUNTS_SQL, True, (
        ("replies", "Chat replies (hub_orion), last 7 days: replies you gave"),
        ("repaired", "Chat replies (hub_orion), last 7 days: replies that were repaired before they were sent"),
    )),
    ("chat stances", CHAT_STANCE_COUNTS_SQL, True, (
        ("relational", "Chat replies (hub_orion), last 7 days: stance regime = relational"),
        ("instrumental", "Chat replies (hub_orion), last 7 days: stance regime = instrumental"),
        ("minimal", "Chat replies (hub_orion), last 7 days: stance regime = minimal"),
        ("other_regime", "Chat replies (hub_orion), last 7 days: stance regime = other"),
        ("unlabeled", "Chat replies (hub_orion), last 7 days: stance regime unlabeled"),
    )),
)

PRIME_SHOWING_READS = (
    ("prime concerns", PRIME_CONCERN_COUNTS_SQL, False, (
        ("held", "Prime, last 7 days (opened-date cohort): concerns opened (total; outcome lines below are subsets of these, closed whenever)"),
        ("settled", "Prime, last 7 days (opened-date cohort): of those opened, settled"),
        ("dropped", "Prime, last 7 days (opened-date cohort): of those opened, dropped unresolved"),
        ("displaced_or_faded", "Prime, last 7 days (opened-date cohort): of those opened, displaced or faded"),
        ("other_or_open", "Prime, last 7 days (opened-date cohort): of those opened, still open or other outcome"),
    )),
    ("prime choices", PRIME_COUNTS_SQL, False, (
        ("picked", "Prime, last 7 days (by occurred_at): times you picked something"),
        ("passed", "Prime, last 7 days (by occurred_at): times you passed on all of them"),
    )),
    ("prime intentions", TOOK_ON_COUNTS_SQL, False, (
        ("took_on", "Prime, last 7 days (by opened_at): things you took on"),
    )),
)

# Honest note about turn-level refusals (issue #4771) rather than fabricating a zero.
_CHAT_REFUSAL_GAP_NOTE = (
    "Turn-level chat refusals are not recorded in a separate table yet (issue #4771), "
    "so they are not counted here."
)


async def gather_showing_readout(
    fetch: Fetch,
    *,
    surface: str,
    now: datetime,
    last_refusal_note: str = "",
) -> ShowingReadout:
    """Gather 7-day counts + earlier-window ranges for ``surface`` (``'chat'`` or ``'prime'``)."""
    if surface not in SHOWING_SURFACES:
        raise ValueError(f"unknown showing surface: {surface!r}")
    now_utc = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    reads = CHAT_SHOWING_READS if surface == "chat" else PRIME_SHOWING_READS
    start = now_utc - COUNT_WINDOW * (EARLIER_WINDOWS + 1)
    win_sec = int(COUNT_WINDOW.total_seconds())

    counts: list[NowCount] = []
    unreadable: dict[str, str] = {}
    notes: list[str] = []

    for name, sql, naive, labels in reads:
        s_arg = start.astimezone(timezone.utc).replace(tzinfo=None) if naive else start
        e_arg = now_utc.astimezone(timezone.utc).replace(tzinfo=None) if naive else now_utc
        try:
            rows = await fetch(sql, s_arg, e_arg, win_sec)
            counts.extend(build_counts(rows, labels, now=now_utc))
        except Exception as exc:  # noqa: BLE001
            logger.warning("self_showing_read_failed surface=%s source=%s", surface, name, exc_info=exc)
            detail = str(exc).strip()
            unreadable[name] = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__

    if surface == "chat":
        notes.append(_CHAT_REFUSAL_GAP_NOTE)
        try:
            vrows = await fetch(LATEST_VOICE_NOTE_SQL, VOICE_NOTE_CONCEPT_ID, now_utc)
            if vrows:
                vrow = vrows[0]
                vday = _day(vrow.get("created_at"))
                vver = int(vrow.get("version") or 0)
                vtext = " ".join(str(vrow.get("content") or "").split())
                notes.append(
                    f"Your latest voice note (v{vver}, written {vday}; detailed voice habits "
                    f"live in lived.voice): {vtext}"
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("self_showing_voice_note_read_failed", exc_info=exc)
            detail = str(exc).strip()
            unreadable["voice note"] = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__

    return ShowingReadout(
        surface=surface,
        now_day=_day(now_utc),
        counts=tuple(counts),
        unreadable=unreadable,
        notes=tuple(notes),
        last_refusal_note=last_refusal_note,
    )


async def gather_showing_notes(fetch: Fetch, *, now: datetime) -> tuple[ShowingNote, ...]:
    """Read newest ``self:showing:chat`` and ``self:showing:prime`` notes for ``self.now``."""
    now_utc = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    rows = await fetch(SHOWING_NOTES_SQL, SHOWING_CHAT_CONCEPT_ID, SHOWING_PRIME_CONCEPT_ID, now_utc)
    by_surface: dict[str, ShowingNote] = {}
    for r in rows:
        cid = str(r.get("concept_id") or "").strip()
        surface = cid.removeprefix("self:showing:") if cid.startswith("self:showing:") else ""
        text = str(r.get("content") or "").strip()
        if surface not in SHOWING_SURFACES or not text:
            continue
        by_surface[surface] = ShowingNote(
            surface=surface,
            concept_id=cid,
            entry_id=str(r.get("entry_id") or ""),
            version=int(r.get("version") or 1),
            day=_day(r.get("created_at")),
            text=text,
        )
    return tuple(by_surface[s] for s in SHOWING_SURFACES if s in by_surface)
