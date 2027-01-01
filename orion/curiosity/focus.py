"""Curiosity focus: one question Orion chose in a chat with Juniper (or, since 2026-10-30, alone
in Prime's between-conversations thinking), offered once to the next regular investigate run.

Design: docs/superpowers/specs/2026-10-16-orion-queue-curiosity-focus-design.md. Table:
services/orion-sql-db/manual_migration_curiosity_focus_request_v1.sql.

Lifecycle, all Hub:

1. Queue (chat turn, the `queue_curiosity_focus` introspect tool): one slot. A new focus REPLACES
   the pending one and the reply names what it replaced -- except that a focus Juniper asked for
   (origin "juniper") is never replaced by Orion's own (origin "self") choice.
2. Take (investigate kickoff, after every gate): the pending row becomes "taken" by that run.
   RELEASE gives it back only when the run was cancelled before Orion saw the prompt.
3. Outcome (turn end): "ran" or "failed", plus the disposition the run wrote on its
   ``:TurnOutcome`` (``focus_disposition``): "explored" or "set_aside:<reason>". No disposition
   is unknown, never explored. A failed run never re-queues the focus.
4. Refused by the organ (curiosity replica, docs/superpowers/specs/2026-11-04-curiosity-replica-design.md
   section 9): before a run takes it, curiosity's own planner may refuse a focus PRIME queued, with a
   one-sentence reason. The row leaves the slot and reads "refused_by_organ"; no run is shown it. A
   focus Juniper asked for, or one Orion chose in a conversation, can never be refused.
5. Carried (``carry_focus``): a run asked for with its own question. The row is written as "taken" by
   that run and never enters the slot, so a pending focus stays where it is. Marked by ``expires_at``
   not later than ``offered_at``: it had no waiting time. RELEASE makes it "expired", never "pending".

The run is SHOWN the focus, not forced: it goes through every normal gate, cooldown and cap. (A carried
run may skip the cooldown and the cap; see ``CuriosityInvestigation.tick`` in Hub.)
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, NamedTuple, Optional, Sequence
from uuid import NAMESPACE_URL, UUID, uuid5

from orion.schemas.curiosity_focus import FOCUS_QUESTION_MAX_CHARS
from orion.schemas.curiosity_replica import STANCE_REASON_MAX

logger = logging.getLogger("orion.curiosity.focus")

MIGRATION = "services/orion-sql-db/manual_migration_curiosity_focus_request_v1.sql"
# The ``refs`` column (Orion Prime step 1, 2026-10-30): ids the question cites, each openable with
# ``python -P -m orion.dig <kind> <id>`` (orion/refs.py). NULL on rows written before it and on any
# question that cites nothing.
REFS_MIGRATION = "services/orion-sql-db/manual_migration_curiosity_focus_request_refs_v1.sql"
# refused_by / refused_reason / refused_act_id (curiosity replica, 2026-11-04). Every focus SELECT names
# them, like ``refs``.
REFUSED_MIGRATION = "services/orion-sql-db/manual_migration_curiosity_focus_request_refused_v1.sql"

# How long a pending focus waits for a run. Measured 2026-10-16 over the 30 days before
# (206 regular investigate runs, durable_admission_runs): the line runs ~7 times right after
# local midnight (daily cap 7, 30 min cooldown), so the longest gap between two runs was 21.1 h
# and no day was skipped. 48 h covers that worst wait plus one whole missed day.
FOCUS_TTL = timedelta(hours=48)

# Hub's cheap read of the one pending focus (services/orion-hub/scripts/curiosity_routes.py), for
# readers that only need "is a focus waiting?" -- Prime's move check. One indexed row read (the partial
# unique index ``curiosity_focus_request_one_pending``), never the whole dashboard. Body:
# ``{"available": bool, "focus": <focus payload> | null, "enabled": bool | null}``; ``available: false``
# means the table could not be read, never "none pending" (#3366: the dashboard took 4-44 s).
PENDING_FOCUS_PATH = "/curiosity/api/focus/pending"

ORIGIN_SELF = "self"
ORIGIN_JUNIPER = "juniper"

PENDING, REPLACED, CLEARED, EXPIRED, TAKEN, RAN, FAILED = (
    "pending", "replaced", "cleared", "expired", "taken", "ran", "failed",
)
# An effective status only: stored as status 'cleared' with ``refused_by`` set (the table's status CHECK
# cannot gain a value additively; see REFUSED_MIGRATION). Every reader in this module sees this word.
REFUSED_BY_ORGAN = "refused_by_organ"
# The reason a refusal carries: one sentence, the replica's answer contract's own bound.
REFUSAL_REASON_MAX = STANCE_REASON_MAX
DISPOSITION_EXPLORED = "explored"
DISPOSITION_SET_ASIDE = "set_aside"
DISPOSITION_CAP = 300

JUNIPER_PROTECTED = (
    "Juniper asked for this focus; it stays until a run takes it or it expires"
)
PENDING_KEPT = "a focus is already waiting for the next run; it is not replaced by a question chosen alone"
REVERIE_CAP_REFUSED = "the reverie focus cap is reached"
# The same words queued again after that focus left the slot (replaced, expired, cleared, refused). Its id is
# derived from the words, so queueing them again can never succeed (reverie Patch 3 reads this prefix).
QUEUED_EARLIER = "this exact focus was queued earlier in this conversation and is now"

_ID_NS = uuid5(NAMESPACE_URL, "orion.curiosity.focus.v1")
# Serializes the multi-statement writers (queue, release, clear) so two of them cannot both
# see "no pending row" and collide on the one-slot index.
LOCK_KEY = 0x0C0F0C05


def focus_id_for(question: str, why: str, origin: str, chat_correlation_id: str | None) -> UUID:
    """Stable id: a retried tool call returns the same row, not a second queue."""
    key = "\x1f".join((question, why, origin, chat_correlation_id or ""))
    return uuid5(_ID_NS, key)


_COLS = (
    "focus_id, question, why, origin, chat_correlation_id, created_at, expires_at, status, "
    "status_at, replaced_by, offered_at, offered_run_id, outcome_stamped_at, turn_ok, "
    "disposition, disposition_raw, refs, refused_by, refused_reason, refused_act_id"
)
# What a reader should call the row now: a pending row past its expiry is expired even before
# the sweep marks it.
_EFFECTIVE = (
    "CASE WHEN status = 'pending' AND expires_at <= now() THEN 'expired' "
    "WHEN status = 'cleared' AND refused_by IS NOT NULL THEN 'refused_by_organ' ELSE status END "
    "AS effective_status"
)

LOCK_SQL = "SELECT pg_advisory_xact_lock($1)"

EXPIRE_SQL = """
UPDATE curiosity_focus_request
   SET status = 'expired', status_at = now()
 WHERE status = 'pending' AND expires_at <= now()
"""

BY_ID_SQL = f"SELECT {_COLS}, {_EFFECTIVE} FROM curiosity_focus_request WHERE focus_id = $1"

PENDING_FOR_UPDATE_SQL = (
    f"SELECT {_COLS}, {_EFFECTIVE} FROM curiosity_focus_request WHERE status = 'pending' FOR UPDATE"
)

REPLACE_SQL = """
UPDATE curiosity_focus_request
   SET status = 'replaced', status_at = now(), replaced_by = $2
 WHERE focus_id = $1 AND status = 'pending'
"""

INSERT_SQL = f"""
INSERT INTO curiosity_focus_request (focus_id, question, why, origin, chat_correlation_id, expires_at, refs)
VALUES ($1, $2, $3, $4, $5, now() + make_interval(secs => $6::double precision), $7::jsonb)
RETURNING {_COLS}, 'pending' AS effective_status
"""

# A focus taken by a run whose end was never recorded (admission never confirmed, Hub died
# mid-turn, an error before dispatch) would read "taken" forever. Past this age it is marked
# failed with turn_ok NULL ("end never recorded"); a late turn end can still stamp it ran.
STALE_TAKEN_AFTER = timedelta(hours=48)

STALE_SQL = """
UPDATE curiosity_focus_request
   SET status = 'failed', status_at = now(), outcome_stamped_at = now()
 WHERE status = 'taken' AND outcome_stamped_at IS NULL
   AND offered_at < now() - make_interval(secs => $1::double precision)
"""

TAKE_SQL = f"""
UPDATE curiosity_focus_request
   SET status = 'taken', status_at = now(), offered_at = now(), offered_run_id = $1
 WHERE focus_id IN (
        SELECT focus_id FROM curiosity_focus_request
         WHERE status = 'pending' AND expires_at > now()
         FOR UPDATE SKIP LOCKED)
RETURNING {_COLS}, 'taken' AS effective_status
"""

# A question that comes with its run: born taken, so it never touches the one slot. The same question can be
# claimed again only while no run has it (it expired in the slot, or its run never started). One statement,
# so two callers cannot both claim it.
CARRY_SQL = f"""
INSERT INTO curiosity_focus_request AS f
       (focus_id, question, why, origin, chat_correlation_id, expires_at, refs, status, offered_at, offered_run_id)
VALUES ($1, $2, $3, $4, $5, now(), $6::jsonb, 'taken', now(), $7)
ON CONFLICT (focus_id) DO UPDATE
   SET status = 'taken', status_at = now(), offered_at = now(), offered_run_id = EXCLUDED.offered_run_id
 WHERE f.offered_run_id IS NULL
   AND (f.status = 'expired' OR (f.status = 'pending' AND f.expires_at <= now()))
RETURNING {_COLS}, 'taken' AS effective_status
"""

# A carried question whose run orion-durable-runs never heard of: the kickoff was lost on the way (or Hub died
# before sending it), so nobody was shown it. ``turn_ok`` NULL = no turn end was ever stamped. The wait covers a
# kickoff still on its way: Hub gives cortex 20 s to answer.
UNREGISTERED_AFTER = timedelta(minutes=10)
# FOR UPDATE: two callers never both free one. The old values are returned, so the log can name the question and its lost run.
FREE_UNREGISTERED_SQL = """
WITH lost AS (
  SELECT f.focus_id, f.offered_run_id, f.offered_at FROM curiosity_focus_request f
   WHERE ($1::uuid IS NULL OR f.focus_id = $1) AND f.expires_at <= f.offered_at
     AND f.status IN ('taken', 'failed') AND f.turn_ok IS NULL
     AND f.offered_at < now() - make_interval(secs => $2::double precision)
     AND NOT EXISTS (SELECT 1 FROM durable_admission_runs r WHERE r.run_id = f.offered_run_id)
     FOR UPDATE)
UPDATE curiosity_focus_request f
   SET status = 'expired', status_at = now(), offered_at = NULL, offered_run_id = NULL, outcome_stamped_at = NULL
  FROM lost WHERE f.focus_id = lost.focus_id
RETURNING lost.focus_id, lost.offered_run_id, lost.offered_at
"""

# Only a row whose outcome was never stamped: once the turn ended, that run saw it. If Orion
# queued a newer focus meanwhile, the newer decision holds the slot and this one reads replaced.
# A carried question (no waiting time) never goes to the slot: a stopped run must not come back later.
RELEASE_SQL = """
UPDATE curiosity_focus_request f
   SET status = CASE WHEN f.expires_at <= f.offered_at THEN 'expired'
                     WHEN p.focus_id IS NULL THEN 'pending' ELSE 'replaced' END,
       replaced_by = CASE WHEN f.expires_at <= f.offered_at THEN NULL ELSE p.focus_id END,
       status_at = now(), offered_at = NULL, offered_run_id = NULL
  FROM (SELECT (SELECT focus_id FROM curiosity_focus_request WHERE status = 'pending' LIMIT 1) AS focus_id) p
 WHERE f.offered_run_id = $1 AND f.status = 'taken' AND f.outcome_stamped_at IS NULL
RETURNING f.focus_id, f.status
"""

# Turn end. A later failing attempt never downgrades a run that already finished with text.
STAMP_SQL = """
UPDATE curiosity_focus_request
   SET status = CASE WHEN $2 THEN 'ran' ELSE 'failed' END,
       status_at = now(), turn_ok = $2,
       disposition = CASE WHEN $5 THEN $3 ELSE disposition END,
       disposition_raw = CASE WHEN $5 THEN $4 ELSE disposition_raw END,
       outcome_stamped_at = now()
 WHERE offered_run_id = $1 AND status IN ('taken', 'ran', 'failed')
   AND NOT (status = 'ran' AND NOT $2)
RETURNING focus_id
"""

# The durable run ended failed / abandoned / cancelled after its turn started, and no turn end
# stamped the row: it failed. Never back to pending.
FAIL_SQL = """
UPDATE curiosity_focus_request
   SET status = 'failed', status_at = now(), turn_ok = false, outcome_stamped_at = now()
 WHERE offered_run_id = $1 AND status = 'taken'
RETURNING focus_id
"""

# The organ's refusal: only a still-pending, unexpired focus Prime queued (origin self, Prime's
# correlation prefix). The same guard the Python check applies, repeated here so a stale read cannot
# refuse a row that changed meanwhile; the table's own CHECK refuses origin 'juniper' a third time.
REFUSE_SQL = f"""
UPDATE curiosity_focus_request
   SET status = 'cleared', status_at = now(), refused_by = $2, refused_reason = $3, refused_act_id = $4
 WHERE focus_id = $1 AND status = 'pending' AND expires_at > now()
   AND origin = 'self' AND (chat_correlation_id LIKE 'prime:%' OR chat_correlation_id LIKE 'letter_verify:%')
RETURNING {_COLS}, 'refused_by_organ' AS effective_status
"""

CLEAR_SQL = """
UPDATE curiosity_focus_request
   SET status = 'cleared', status_at = now()
 WHERE focus_id = $1 AND status = 'pending' AND expires_at > now()
RETURNING focus_id
"""

PENDING_SQL = (
    f"SELECT {_COLS}, {_EFFECTIVE} FROM curiosity_focus_request "
    "WHERE status = 'pending' AND expires_at > now()"
)

RECENT_SQL = (
    f"SELECT {_COLS}, {_EFFECTIVE}, count(*) OVER () AS total FROM curiosity_focus_request "
    "WHERE ($1::timestamptz IS NULL OR created_at >= $1) "
    "ORDER BY created_at DESC, focus_id DESC LIMIT $2"
)

FOR_RUNS_SQL = (
    f"SELECT {_COLS}, {_EFFECTIVE} FROM curiosity_focus_request WHERE offered_run_id = ANY($1::text[])"
)


class FocusRefused(ValueError):
    """The focus was not queued; the message says why in plain words."""


@dataclass(frozen=True)
class FocusRow:
    focus_id: str
    question: str
    why: str
    origin: str
    status: str
    created_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    status_at: Optional[datetime] = None
    chat_correlation_id: Optional[str] = None
    replaced_by: Optional[str] = None
    offered_at: Optional[datetime] = None
    offered_run_id: Optional[str] = None
    outcome_stamped_at: Optional[datetime] = None
    turn_ok: Optional[bool] = None
    disposition: Optional[str] = None
    disposition_raw: Optional[str] = None
    # [{"kind", "id"}, ...] as stored (orion/refs.py RefV1 shape); empty when none.
    refs: tuple[dict[str, str], ...] = ()
    # Set only on a focus the organ refused (status REFUSED_BY_ORGAN): who, why, and the refusal's act.
    refused_by: Optional[str] = None
    refused_reason: Optional[str] = None
    refused_act_id: Optional[str] = None


def _refs_value(raw: Any) -> tuple[dict[str, str], ...]:
    """The stored refs column (asyncpg hands jsonb back as text), each one re-checked against its
    kind's id shape (orion/refs.py): the focus section prints a command built from these, so a value
    that is not a valid reference is dropped and logged, never printed. (The column itself must
    exist: every focus SELECT names it, see REFS_MIGRATION.)"""
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except ValueError:
            logger.warning("curiosity_focus_refs_unreadable raw=%r", str(raw)[:120])
            return ()
    if not isinstance(raw, list):
        return ()
    from orion.refs import RefV1

    out = []
    for item in raw:
        try:
            ref = RefV1.model_validate(item)
        except ValueError:
            logger.warning("curiosity_focus_ref_invalid ref=%r", str(item)[:120])
            continue
        out.append({"kind": ref.kind, "id": ref.id})
    return tuple(out)


def _row(r: Any) -> FocusRow:
    return FocusRow(
        focus_id=str(r["focus_id"]),
        question=str(r["question"] or ""),
        why=str(r["why"] or ""),
        origin=str(r["origin"] or ""),
        status=str(r["effective_status"] or r["status"]),
        created_at=r["created_at"],
        expires_at=r["expires_at"],
        status_at=r["status_at"],
        chat_correlation_id=r["chat_correlation_id"],
        replaced_by=str(r["replaced_by"]) if r["replaced_by"] is not None else None,
        offered_at=r["offered_at"],
        offered_run_id=r["offered_run_id"],
        outcome_stamped_at=r["outcome_stamped_at"],
        turn_ok=r["turn_ok"],
        disposition=r["disposition"],
        disposition_raw=r["disposition_raw"],
        refs=_refs_value(r["refs"]),
        refused_by=r["refused_by"],
        refused_reason=r["refused_reason"],
        refused_act_id=r["refused_act_id"],
    )


@dataclass(frozen=True)
class QueueResult:
    focus: FocusRow
    replaced: Optional[FocusRow]
    already_queued: bool


async def queue_focus(
    pool: Any, *, question: str, why: str, origin: str, chat_correlation_id: Optional[str],
    ttl: timedelta = FOCUS_TTL, keep_pending: bool = False, refs: Sequence[dict[str, str]] = (),
) -> QueueResult:
    """Put ``question`` in the one pending slot. Raises FocusRefused (nothing written) when a
    Juniper-origin focus holds the slot and this is Orion's own choice, or, with ``keep_pending``
    (Prime's between-conversations questions), when ANY focus is pending: a question chosen in a
    conversation outranks one chosen alone. Database errors raise: the caller cannot know whether
    the commit happened."""
    if origin not in (ORIGIN_SELF, ORIGIN_JUNIPER):
        raise FocusRefused(f"origin must be 'self' or 'juniper', not {origin!r}")
    focus_id = focus_id_for(question, why, origin, chat_correlation_id)
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(LOCK_SQL, LOCK_KEY)
            existing = await conn.fetchrow(BY_ID_SQL, focus_id)
            if existing is not None:
                if existing["effective_status"] in (REPLACED, EXPIRED, CLEARED, REFUSED_BY_ORGAN):
                    # The same words from the same chat turn, but that focus is no longer queued:
                    # an ok=true here would let Orion say "queued" when nothing is.
                    raise FocusRefused(
                        f"{QUEUED_EARLIER} "
                        f"{existing['effective_status']}; nothing was queued. Reword it to queue it again"
                    )
                return QueueResult(focus=_row(existing), replaced=None, already_queued=True)
            await conn.execute(EXPIRE_SQL)
            current = await conn.fetchrow(PENDING_FOR_UPDATE_SQL)
            if current is not None and current["origin"] == ORIGIN_JUNIPER and origin == ORIGIN_SELF:
                # Raising inside the transaction rolls back the expiry sweep too: nothing written.
                raise FocusRefused(JUNIPER_PROTECTED + f" (pending: {str(current['question'])[:200]!r})")
            if current is not None and keep_pending and not (
                    _is_door_correlation(current["chat_correlation_id"])
                    and not str(chat_correlation_id or "").startswith(LETTER_VERIFY_CORRELATION_PREFIX)):
                # A focus the self-question door queued is the one pending focus that a question chosen
                # alone (Prime) may replace: the door only borrows a free slot, it never holds Prime out. Hub's note
                # that a fix is confirmed is no question Orion chose, so it waits for the door's too.
                raise FocusRefused(PENDING_KEPT + f" (pending: {str(current['question'])[:200]!r})")
            if current is not None:
                await conn.execute(REPLACE_SQL, current["focus_id"], focus_id)
            inserted = await conn.fetchrow(
                INSERT_SQL, focus_id, question, why, origin, chat_correlation_id, ttl.total_seconds(),
                json.dumps([{"kind": r["kind"], "id": r["id"]} for r in refs]) if refs else None,
            )
    replaced = None
    if current is not None:
        replaced = _row({**dict(current), "status": REPLACED, "effective_status": REPLACED,
                         "replaced_by": focus_id})
    return QueueResult(focus=_row(inserted), replaced=replaced, already_queued=False)


@dataclass(frozen=True)
class CarriedQuestion:
    """Prime's question for a run of its own. The same bounds as a queued focus: nothing is cut or dropped
    silently. Prime thinks alone, so its origin is always "self", and ``correlation_id`` is ``prime:<thought_id>``."""

    question: str
    why: str
    correlation_id: str
    refs: tuple[dict[str, str], ...] = ()

    def __post_init__(self) -> None:
        for name in ("question", "why"):
            text = getattr(self, name)
            if not str(text or "").strip():
                raise ValueError(f"a carried question needs its {name}")
            if len(text) > FOCUS_QUESTION_MAX_CHARS:
                raise ValueError(f"{name} is over {FOCUS_QUESTION_MAX_CHARS} characters")
        prefix, _, thought_id = str(self.correlation_id or "").partition(":")
        if f"{prefix}:" != PRIME_CORRELATION_PREFIX or not thought_id.strip():
            raise ValueError("a carried question names Prime's thought: prime:<thought_id>")
        from orion.refs import RefV1

        for ref in self.refs:
            RefV1.model_validate(ref)


class FocusAlreadyAsked(FocusRefused):
    """This exact question already has a row that cannot be claimed; ``focus`` is that row."""

    def __init__(self, focus: FocusRow) -> None:
        super().__init__(f"this question is already {focus.status} (focus {focus.focus_id}, run {focus.offered_run_id})")
        self.focus = focus


async def carry_focus(pool: Any, carried: CarriedQuestion, *, run_id: str) -> FocusRow:
    """Write ``carried`` as taken by ``run_id``, without touching the pending slot. The id is the one
    ``queue_focus`` would give it, so Prime's act can name it beforehand. Raises FocusAlreadyAsked, or the
    database error: the caller must not start the run without its question."""
    focus_id = focus_id_for(carried.question, carried.why, ORIGIN_SELF, carried.correlation_id)
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            CARRY_SQL, focus_id, carried.question, carried.why, ORIGIN_SELF, carried.correlation_id,
            json.dumps([{"kind": r["kind"], "id": r["id"]} for r in carried.refs]) if carried.refs else None, run_id,
        )
        if row is None:
            existing = await conn.fetchrow(BY_ID_SQL, focus_id)
            if existing is None:
                raise RuntimeError(f"focus {focus_id} was neither written nor found")
            raise FocusAlreadyAsked(_row(existing))
    return _row(row)


def never_waited(focus: FocusRow) -> bool:
    """A carried question that was not in the slot first: it has no time it was queued."""
    return was_carried(focus) and focus.expires_at == focus.created_at


class LostRun(NamedTuple):
    """A carried question that was freed, and the run that never reached orion-durable-runs."""

    focus_id: str
    run_id: str
    sent_at: datetime


async def free_unregistered(pool: Any, focus_id: Optional[str] = None) -> list[LostRun]:
    """Free a carried question whose run was never registered: it can be asked again, and its record says the run
    never started. No ``focus_id``: every such question. Only for a Hub that registers its runs (durable
    admission). Returns what was freed, and logs each; empty when there is none, or on any doubt. Never raises."""
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(FREE_UNREGISTERED_SQL, UUID(focus_id) if focus_id else None, UNREGISTERED_AFTER.total_seconds())
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_focus_free_unregistered_failed focus_id=%s err=%s", focus_id, exc)
        return []
    lost = [LostRun(str(r["focus_id"]), str(r["offered_run_id"]), r["offered_at"]) for r in rows]
    for n, one in enumerate(lost, 1):
        # A run that registers after this line was a late one: its id is here to look for.
        logger.warning("curiosity_carried_question_freed focus_id=%s lost_run=%s sent_at=%s by=%s n=%d/%d",
                       one.focus_id, one.run_id, one.sent_at.isoformat(), "asked_again" if focus_id else "tick", n, len(lost))
    return lost


def was_carried(focus: FocusRow) -> bool:
    """The question came with its run: ``expires_at`` is the moment it was written, so it had no time to wait.
    (An expired question from the slot, claimed later, is older than its ``offered_at`` in the same way.)"""
    if focus.expires_at is None:
        return False
    return focus.expires_at == focus.created_at or (
        focus.offered_at is not None and focus.expires_at <= focus.offered_at)


async def take_focus(pool: Any, *, run_id: str) -> Optional[FocusRow]:
    """Claim the pending focus for one run. None when there is none, or on any failure: a
    missing table (migration not applied) or a down pool must not break the kickoff."""
    if pool is None or not run_id:
        return None
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(EXPIRE_SQL)
                await conn.execute(STALE_SQL, STALE_TAKEN_AFTER.total_seconds())
                rows = await conn.fetch(TAKE_SQL, run_id)
    except Exception as exc:  # noqa: BLE001 -- see docstring
        logger.warning("curiosity_focus_take_failed run=%s err=%s", run_id, exc)
        return None
    return _row(rows[0]) if rows else None


async def release_focus(pool: Any, *, run_id: str) -> Optional[str]:
    """Give a run's focus back when the run was cancelled before Orion saw it. Returns the new
    status ('pending' or 'replaced') or None. Never raises."""
    if pool is None or not run_id:
        return None
    try:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(LOCK_SQL, LOCK_KEY)
                rows = await conn.fetch(RELEASE_SQL, run_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_focus_release_failed run=%s err=%s", run_id, exc)
        return None
    return str(rows[0]["status"]) if rows else None


async def stamp_focus_outcome(
    pool: Any, *, run_id: str, turn_ok: bool, disposition: Optional[str], disposition_raw: Optional[str],
    graph_read: bool = True,
) -> Optional[str]:
    """Turn end for the run that took a focus. Returns the focus_id stamped, or None (no focus
    for this run, or a failure -- logged). Never raises. ``graph_read`` False: the disposition
    could not be read this time, so a disposition an earlier attempt recorded is kept."""
    if pool is None or not run_id:
        return None
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(STAMP_SQL, run_id, bool(turn_ok), disposition, disposition_raw, bool(graph_read))
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_focus_stamp_failed run=%s err=%s", run_id, exc)
        return None
    return str(rows[0]["focus_id"]) if rows else None


async def fail_focus(pool: Any, *, run_id: str) -> Optional[str]:
    """The run ended without a turn end stamping its focus, after Orion may have seen it."""
    if pool is None or not run_id:
        return None
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(FAIL_SQL, run_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("curiosity_focus_fail_stamp_failed run=%s err=%s", run_id, exc)
        return None
    return str(rows[0]["focus_id"]) if rows else None


class OrganRefusalNotAllowed(ValueError):
    """The organ may not refuse this focus; the message says why in plain words. Nothing was written."""


def organ_refusal_blocker(focus: Optional[FocusRow]) -> Optional[str]:
    """Why the organ may NOT refuse ``focus``, or None when it may. Refusal applies to Prime's acts only
    (design section 9; Juniper 2026-11-04): never a focus Juniper asked for, never one Orion chose in a
    conversation, and only while it is still waiting in the slot (a run that took it was already shown it)."""
    if focus is None:
        return "no such focus"
    if focus.origin == ORIGIN_JUNIPER:
        return "Juniper asked for this focus; the organ can challenge it but never refuse it"
    if not (is_prime_focus(focus) or is_letter_verify_focus(focus)):
        return "Orion chose this focus in a conversation, not Prime; only Prime's focus can be refused"
    if focus.status != PENDING:
        return f"the focus is {focus.status}, not waiting in the slot; only a pending focus can be refused"
    return None


async def refuse_focus(
    pool: Any, *, focus_id: UUID | str, refused_by: str, reason: str, act_id: Optional[str] = None,
) -> FocusRow:
    """The organ refuses a pending Prime focus: it leaves the slot as REFUSED_BY_ORGAN with the reason, and
    no run is shown it. Raises OrganRefusalNotAllowed (nothing written) when ``organ_refusal_blocker`` names a
    reason, when the reason is empty or longer than REFUSAL_REASON_MAX, or when the row changed between the
    read and the write. Database errors raise, as in ``queue_focus``."""
    words = " ".join(str(reason or "").split())
    if not words:
        raise OrganRefusalNotAllowed("a refusal must carry a reason")
    if len(words) > REFUSAL_REASON_MAX:
        raise OrganRefusalNotAllowed(f"the reason is over {REFUSAL_REASON_MAX} characters")
    if not str(refused_by or "").strip():
        raise OrganRefusalNotAllowed("a refusal must name who refused")
    try:
        focus_id = UUID(str(focus_id))
    except ValueError:
        raise OrganRefusalNotAllowed(f"not a focus id: {str(focus_id)[:60]!r}") from None
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(LOCK_SQL, LOCK_KEY)
            existing = await conn.fetchrow(BY_ID_SQL, focus_id)
            blocker = organ_refusal_blocker(_row(existing) if existing is not None else None)
            if blocker is not None:
                raise OrganRefusalNotAllowed(blocker)
            row = await conn.fetchrow(REFUSE_SQL, focus_id, refused_by, words, act_id)
    if row is None:
        raise OrganRefusalNotAllowed("the focus left the slot before the refusal landed")
    return _row(row)


async def clear_focus(pool: Any, *, focus_id: UUID) -> bool:
    """Juniper's Clear button: a pending focus becomes 'cleared'. False when it was not pending."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(LOCK_SQL, LOCK_KEY)
            rows = await conn.fetch(CLEAR_SQL, focus_id)
    return bool(rows)


async def read_pending(pool: Any) -> Optional[FocusRow]:
    async with pool.acquire() as conn:
        row = await conn.fetchrow(PENDING_SQL)
    return _row(row) if row is not None else None


async def read_recent(pool: Any, *, since: Optional[datetime], limit: int) -> tuple[list[FocusRow], int]:
    async with pool.acquire() as conn:
        rows = await conn.fetch(RECENT_SQL, since, int(limit))
    total = int(rows[0]["total"]) if rows else 0
    return [_row(r) for r in rows], total


async def read_for_runs(pool: Any, run_ids: Sequence[str]) -> dict[str, FocusRow]:
    if not run_ids:
        return {}
    async with pool.acquire() as conn:
        rows = await conn.fetch(FOR_RUNS_SQL, list(run_ids))
    return {str(r["offered_run_id"]): _row(r) for r in rows}


# --- the disposition, read from the run's own :TurnOutcome ------------------------------------

_SET_ASIDE = re.compile(r"^set[\s_-]?aside\s*[:\-–—]\s*(?P<reason>.+)$", re.IGNORECASE | re.DOTALL)


def parse_disposition(raw: Any) -> tuple[Optional[str], Optional[str]]:
    """(disposition, disposition_raw). ``explored`` or ``set_aside:<reason>``; anything else is
    unknown (None) with the raw text kept, so a malformed answer is visible, not guessed."""
    text = " ".join(str(raw or "").split())
    if not text:
        return None, None
    if text.casefold() == DISPOSITION_EXPLORED:
        return DISPOSITION_EXPLORED, None
    m = _SET_ASIDE.match(text)
    if m and m.group("reason").strip():
        return f"{DISPOSITION_SET_ASIDE}:{m.group('reason').strip()[:DISPOSITION_CAP]}", None
    return None, text[:DISPOSITION_CAP]


def disposition_cypher(run_id: str) -> str:
    # The same run-id shape outcome_for_run_cypher accepts: nothing else reaches Cypher.
    from orion.curiosity.worldview import _RUN_ID_RE, LABEL_TURN_OUTCOME

    if not _RUN_ID_RE.match(str(run_id or "")):
        raise ValueError(f"refusing to build Cypher for a non-hex run_id: {run_id!r}")
    return (
        f"MATCH (t:{LABEL_TURN_OUTCOME}) WHERE t.run_id = '{run_id}' AND t.focus_disposition IS NOT NULL "
        "RETURN t.focus_disposition AS focus_disposition ORDER BY t.written_at DESC LIMIT 1"
    )


def read_disposition(reader: Any, run_id: str) -> tuple[Optional[str], Optional[str], bool]:
    """(disposition, disposition_raw, graph_read). Synchronous; callers use asyncio.to_thread.
    graph_read False: the graph could not answer, so the disposition is unknown for that reason."""
    if reader is None:
        return None, None, False
    try:
        rows = reader.query(disposition_cypher(run_id))
    except Exception as exc:  # noqa: BLE001 -- unknown, never explored
        logger.warning("curiosity_focus_disposition_unreadable run=%s err=%s", run_id, exc)
        return None, None, False
    if not rows:
        return None, None, True
    disposition, raw = parse_disposition(rows[0].get("focus_disposition"))
    return disposition, raw, True


# --- plain words, shared by the kickoff, the read tool and Hub --------------------------------

FOCUS_HEADER = "THE FOCUS YOU QUEUED FOR THIS RUN"
CARRIED_HEADER = "THE QUESTION YOU ASKED THIS RUN FOR"
LETTER_VERIFY_HEADER = "A FOCUS HUB PUT HERE FOR THIS RUN"


# Prime's resident loop (services/orion-mind/app/prime_loop.py) stores "prime:<thought_id>" as the
# row's chat_correlation_id: the question was chosen between conversations, not in a chat.
PRIME_CORRELATION_PREFIX = "prime:"


def is_prime_focus(focus: FocusRow) -> bool:
    return str(focus.chat_correlation_id or "").startswith(PRIME_CORRELATION_PREFIX)


# The self-question door (services/orion-hub/scripts/self_question_door.py) stores
# "self_question_door:<question_id>" when it routes a question Orion wrote for its own self-inquiry,
# which the judge read as about how a part of Orion works, to this line instead.
DOOR_CORRELATION_PREFIX = "self_question_door:"


def _is_door_correlation(chat_correlation_id: Any) -> bool:
    return str(chat_correlation_id or "").startswith(DOOR_CORRELATION_PREFIX)


def is_door_focus(focus: FocusRow) -> bool:
    return _is_door_correlation(focus.chat_correlation_id)


# Hub (services/orion-hub/scripts/letter_verify_desk.py) stores "letter_verify:<pull request>" when Orion's live check of a
# merged fix confirmed it. Hub wrote the words from Orion's own verdict, so no reader may say Orion chose the question.
LETTER_VERIFY_CORRELATION_PREFIX = "letter_verify:"


def is_letter_verify_focus(focus: FocusRow) -> bool:
    return str(focus.chat_correlation_id or "").startswith(LETTER_VERIFY_CORRELATION_PREFIX)


# Hub (services/orion-hub/scripts/curiosity_focus_listener.py) stores "reverie:<question_id>" when a quiet-stretch
# reverie (orion-thought) left the question: Orion chose it alone, not in a conversation.
REVERIE_CORRELATION_PREFIX = "reverie:"


def is_reverie_focus(focus: FocusRow) -> bool:
    return str(focus.chat_correlation_id or "").startswith(REVERIE_CORRELATION_PREFIX)


BEFORE_YOU_LOOK = [
    "",
    "Before you look, say to yourself in a sentence or two:",
    "    - Why does this matter to you?",
    "    - Who or what could know the answer: a record, something you can go and see, or a person?",
    "Then look. If the answer is in no record and Juniper would know it, you may ask her; you do not have to. "
    "How is under LAST below.",
]


def format_focus_section(focus: Optional[FocusRow], *, can_ask_juniper: bool = False) -> list[str]:
    """``can_ask_juniper``: a question from a reverie may end as a card for her (orion.curiosity.ask_juniper)."""
    if focus is None:
        return []
    header = LETTER_VERIFY_HEADER if is_letter_verify_focus(focus) else FOCUS_HEADER
    if focus.origin == ORIGIN_JUNIPER:
        # The origin is Orion's own tag and means "it came from her". It is no proof that she asked (PR #6099).
        # Hub takes this origin only from a chat turn and stores its id; a row without one names no chat.
        queued = "During a chat turn you queued this" if focus.chat_correlation_id else "You queued this"
        who = (f"{queued} and marked it as coming from Juniper. The mark does not prove "
               "that she raised it or asked for it. The question, as you queued it")
    elif was_carried(focus):
        header = CARRIED_HEADER
        who = ("Between conversations, in your own slow thinking (Prime), you asked for this run to start now, "
               "for this question")
    elif is_prime_focus(focus):
        who = ("Between conversations, in your own slow thinking (Prime), you chose this as what your "
               "next curiosity run should look at")
    elif is_door_focus(focus):
        who = ("You wrote this question for your own self-inquiry. The self-question door sent it to this line, "
               "to be dug into here instead of sat with there")
    elif is_letter_verify_focus(focus):
        who = ("You checked a merged fix on the running system and found that it works. Hub put this here because of "
               "that; you did not choose the question")
    elif is_reverie_focus(focus):
        who = "Alone, in a quiet stretch (a reverie), you left this question for your next curiosity run"
    else:
        who = "In a conversation with Juniper you chose this as what your next curiosity run should look at"
    return [
        f"{header} (shown to you once).",
        f"{who}:",
        "",
        f"    {' '.join(focus.question.split())}",
        (f"    Why the door sent it (Hub's words, not yours): {' '.join(focus.why.split())}" if is_door_focus(focus)
         else f"    Why Hub put it here: {' '.join(focus.why.split())}" if is_letter_verify_focus(focus)
         else f"    Why, in your words then: {' '.join(focus.why.split())}"),
        "",
        *_refs_lines(focus),
        "It is an offer, not an order. You can explore it in this run or set it aside. Either way, "
        "say which on your :TurnOutcome at the end (the node is described under LAST below):",
        '    focus_disposition: "explored"                     // if you looked into it in this run',
        '    focus_disposition: "set_aside: <why not, in plain words>"   // if you did not',
        "Hub reads that back onto the focus, and Juniper and your curiosity tool show it. If you "
        "write no focus_disposition, it is recorded as unknown, not as explored.",
        *_needs_lines(focus),
        *(BEFORE_YOU_LOOK if can_ask_juniper and is_reverie_focus(focus) else []),
        "",
    ]


def _needs_lines(focus: FocusRow) -> list[str]:
    """How a run Prime asked for says what it found and that it needs Juniper (orion/prime/gate.py). Only these runs have a gate record to read it."""
    if not was_carried(focus) or not is_prime_focus(focus):
        return []
    from orion.prime.gate import ENDING_INSTRUCTION

    return ["", ENDING_INSTRUCTION]


def _refs_lines(focus: FocusRow) -> list[str]:
    """What the question cites, each with the one command that opens it (orion/refs.py)."""
    if not focus.refs:
        return []
    from orion.refs import KINDS, RefV1, dig_command

    lines = ["It cites these; open each one with the command shown (the same read that checked it exists):"]
    for r in focus.refs:
        spec = KINDS.get(r["kind"])
        what = f" -- {spec.what}" if spec else ""
        lines.append(f"    {r['kind']} {r['id']}{what}: {dig_command(RefV1.model_validate(r))}")
    return [*lines, ""]


def focus_story(focus: FocusRow) -> str:
    """One line: queued -> taken by run X -> disposition / expired / replaced / failed."""

    def at(value: Optional[datetime]) -> str:
        return value.strftime("%Y-%m-%d %H:%M UTC") if value is not None else "?"

    who = ("you marked it as coming from Juniper" if focus.origin == ORIGIN_JUNIPER
           else "you chose it between conversations" if is_prime_focus(focus)
           else "you wrote it for self-inquiry; the door sent it here" if is_door_focus(focus)
           else "you left it in a quiet stretch" if is_reverie_focus(focus)
           else "Hub put it here after your live check of a merged fix" if is_letter_verify_focus(focus)
           else "you chose it")
    # A question that waited in the slot, expired, and then got a run of its own was queued AND carried.
    carried = was_carried(focus)
    parts = [] if never_waited(focus) else [f"queued {at(focus.created_at)} ({who})"]
    if carried:
        parts.append(f"asked with a run of its own {at(focus.offered_at or focus.created_at)} ({who})")
    status = focus.status
    if status == PENDING:
        parts.append(f"waiting for the next regular investigate run (expires {at(focus.expires_at)})")
    elif status == EXPIRED and was_carried(focus):
        parts.append(f"that run never started {at(focus.status_at)}; it did not go to the waiting slot")
    elif status == EXPIRED:
        parts.append(f"expired {at(focus.expires_at)}; no run took it")
    elif status == REPLACED:
        parts.append(f"replaced by a newer focus ({focus.replaced_by or '?'}) before a run took it")
    elif status == CLEARED:
        parts.append(f"cleared by Juniper in Hub {at(focus.status_at)} before a run took it")
    elif status == REFUSED_BY_ORGAN:
        parts.append(f"refused by {focus.refused_by or '?'} {at(focus.status_at)} before a run took it, "
                     f"so no run was shown it; its reason: {focus.refused_reason or '?'}")
    else:
        parts.append(f"taken by run {focus.offered_run_id} {at(focus.offered_at)}")
        if status == TAKEN:
            parts.append("the run has not finished, or its end was not recorded")
        elif status == FAILED and focus.turn_ok is None:
            parts.append("the run's end was never recorded, so it is counted as failed; the focus is not re-queued")
        elif status == FAILED:
            parts.append("the run failed; the focus is not re-queued")
        elif status == RAN:
            parts.append(f"run finished; disposition: {disposition_words(focus)}")
    return " -> ".join(parts)


def disposition_words(focus: FocusRow) -> str:
    if focus.disposition == DISPOSITION_EXPLORED:
        return "explored"
    if focus.disposition and focus.disposition.startswith(DISPOSITION_SET_ASIDE + ":"):
        return "set aside: " + focus.disposition.split(":", 1)[1]
    if focus.disposition_raw:
        return f"unknown (the run wrote {focus.disposition_raw!r}, which is neither explored nor set_aside:<reason>)"
    return "unknown (the run recorded none)"
