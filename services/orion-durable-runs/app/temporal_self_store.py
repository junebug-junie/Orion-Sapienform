"""Persistence for the Temporal Self chronicle (``manual_migration_temporal_self_v1.sql``).

One transaction per window (``commit_window``) writes new events, changed arcs, closed days, the
current-day frame, the cursors and the reducer state, in that order. The reducer state is the
restart point: it is written in the same transaction as everything derived from it, so after a
crash the chronicle resumes from the last committed window and re-reads exactly what it had not
yet committed.

Loads are tolerant: a stored state or frame that no longer validates (a schema change, a reducer
version bump) is reported, never raised, so a stale row cannot crash-loop the writer.
"""

from __future__ import annotations

import gzip
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional

from orion.schemas.said import speaker_is_juniper_sql
from orion.schemas.temporal_self import (
    CATCHUP_READER_KEY,
    TemporalSelfArcV1,
    TemporalSelfDayV1,
    TemporalSelfEventV1,
    TemporalSelfFrameV1,
    TemporalSelfStateV1,
    sql_model_cite,
)
from orion.temporal_self.arcs import AVAILABLE_AT_KINDS
from orion.integration.coverage import RATE_CITES_MADE_SQL, RATE_KINDS_SQL, RATE_USES_SQL
from orion.prime.hunger import (HUNGER_COUNTS_SQL, HUNGER_HELD_OUTPUT_USED, HUNGER_OUTCOME, HUNGER_OWN_PURSUIT, HUNGER_OWN_THOUGHT, HUNGER_USED_SQL,
                                SENTINEL_COUNTS_SQL)
from orion.temporal_self.now import stored_payload_surprise
from orion.temporal_self.sentinel_guard import FINDING_KIND, refusal
from orion.vision.room_visit import OPEN_VISITS_SQL, current_visits, label_open_company

logger = logging.getLogger("orion-durable-runs.temporal_self_store")

STATE_ID = "orion"
# Every chronicle transaction is bounded: a stalled statement fails the window (retried next step)
# instead of holding the regulate thread.
STATEMENT_TIMEOUT = "30s"
PROJECTION_ID = "current_day"
READ_WATERMARK = "read_watermark"


@dataclass
class WindowWrite:
    """Everything one window commits."""

    state: TemporalSelfStateV1
    watermark: datetime
    frame: TemporalSelfFrameV1
    events: list[TemporalSelfEventV1] = field(default_factory=list)
    late_events: list[TemporalSelfEventV1] = field(default_factory=list)
    arcs: list[TemporalSelfArcV1] = field(default_factory=list)
    days: list[TemporalSelfDayV1] = field(default_factory=list)
    now: Optional[datetime] = None
    origin: Optional[datetime] = None
    # The watermark this window started from (None on the first window after a fresh start).
    # The commit refuses if the stored watermark moved: a second writer, or a stale cache.
    expected_prev: Optional[datetime] = None
    state_gz: Optional[bytes] = None   # pack_state(state), precomputed off the event loop
    # event_id -> salience (Orion's now, integration patch 1); absent ids are stored NULL.
    salience: dict[str, Optional[float]] = field(default_factory=dict)
    # Stored embodied_action and choice_sitting events re-read with a moved available time (chronicle REVISABLE_KINDS): written, never
    # folded, so INSERT_EVENT_SQL's revision branch can update the stored words. Written with late=True so the
    # stored late_unfolded flag is kept as it is (old AND true = old).
    revisions: list[TemporalSelfEventV1] = field(default_factory=list)


@dataclass
class LoadedState:
    state: Optional[TemporalSelfStateV1]
    watermark: Optional[datetime]
    origin: Optional[datetime] = None
    error: Optional[str] = None


class StaleWriterError(RuntimeError):
    """The stored watermark is not the one this window started from."""


# The revision test for embodied_action, the first kind whose stored event may be updated (issue #4788; PR #4797 review, question 2).
# Data fields only: the verdict and payload status (a late ack, timeout -> completed, or a second terminal outcome),
# the reason, the witness fields and the earlier outcomes. Never the label text: the label is code-written from these
# fields, so a deploy that only changes its wording must not mark every re-read drive revised (PR #4797 review 2).
# When a data field changed, the label is rewritten with the rest. available_at alone (stored_at moved, nothing else)
# is not a revision: it only moves the stored available_at (_MOVED below), so the chronicle's moved-row test stops
# seeing the row as moved.
_EMBODIED = "temporal_self_event.source_kind = 'embodied_action'"
_REVISED = ("(" + _EMBODIED + " AND (temporal_self_event.verdict IS DISTINCT FROM EXCLUDED.verdict"
            + "".join(f" OR temporal_self_event.payload_json->'{k}' IS DISTINCT FROM EXCLUDED.payload_json->'{k}'"
                      for k in ("status", "reason", "witness_reason", "motion_observed", "earlier_outcomes"))
            + "))")
# The second kind (issue #5348): a sitting of choices stored short of a row, when the missing row lands after the
# 10-minute wait. Only a fuller copy replaces a shorter one, so "(1 not saved)" is taken back and nothing is lost.
_REVISED = ("(" + _REVISED + " OR (temporal_self_event.source_kind = 'choice_sitting'"
            " AND (EXCLUDED.payload_json->>'not_saved')::int < (temporal_self_event.payload_json->>'not_saved')::int))")
# Two more: Juniper took back a name correction, or whom she named on a card. Only that way round: a stored withdrawal never turns back.
_REVISED = ("(" + _REVISED + " OR (temporal_self_event.source_kind IN ('name_correction', 'who_told')"
            " AND EXCLUDED.payload_json->>'withdrawn_at' IS NOT NULL AND temporal_self_event.payload_json->>'withdrawn_at' IS NULL))")
# And a chat turn with lines on autopilot whose end was corrected: its reply was saved after it was marked as dead. Only that way round.
_REVISED = ("(" + _REVISED + " OR (temporal_self_event.source_kind = 'autopilot_turn'"
            " AND EXCLUDED.payload_json->>'turn_end' = 'answered' AND temporal_self_event.payload_json->>'turn_end' <> 'answered'))")
_MOVED = ("(" + _EMBODIED + " AND temporal_self_event.payload_json->'available_at'"
          " IS DISTINCT FROM EXCLUDED.payload_json->'available_at')")
# The words being replaced, kept in payload.supersedes (oldest first) so a cite made against them stays auditable
# (PR #4797 review, question 3). The SET expressions read the old row, so these are the superseded values.
_SUPERSEDED_ENTRY = ("jsonb_build_object('label', temporal_self_event.label,"
                     " 'verdict', temporal_self_event.verdict,"
                     " 'reason', temporal_self_event.payload_json->'reason',"
                     " 'witness_reason', temporal_self_event.payload_json->'witness_reason',"
                     " 'motion_observed', temporal_self_event.payload_json->'motion_observed',"
                     " 'ingested_at', temporal_self_event.ingested_at)")
_REVISED_PAYLOAD = ("EXCLUDED.payload_json || jsonb_build_object('supersedes',"
                    " COALESCE(temporal_self_event.payload_json->'supersedes', '[]'::jsonb)"
                    " || jsonb_build_array(" + _SUPERSEDED_ENTRY + "))")
INSERT_EVENT_SQL = """
INSERT INTO temporal_self_event (event_id, day_id, occurred_at, source_kind, source_table, source_ref,
  correlation_id, subject_ref, related_refs, label, verdict, payload_json, late_unfolded, salience, surprise_nats)
VALUES (%(event_id)s, %(day_id)s, %(occurred_at)s, %(source_kind)s, %(source_table)s, %(source_ref)s,
  %(correlation_id)s, %(subject_ref)s, %(related_refs)s, %(label)s, %(verdict)s, %(payload)s::jsonb, %(late)s,
  %(salience)s, %(surprise_nats)s)
ON CONFLICT (event_id) DO UPDATE SET
  late_unfolded = temporal_self_event.late_unfolded AND EXCLUDED.late_unfolded,
  label = CASE WHEN {_W} THEN EXCLUDED.label ELSE temporal_self_event.label END,
  verdict = CASE WHEN {_W} THEN EXCLUDED.verdict ELSE temporal_self_event.verdict END,
  related_refs = CASE WHEN temporal_self_event.source_kind IN ('choice_sitting', 'name_correction') AND {_W} THEN EXCLUDED.related_refs
    ELSE temporal_self_event.related_refs END,
  payload_json = CASE WHEN {_W} THEN {_P}
    WHEN {_M} THEN jsonb_set(temporal_self_event.payload_json, '{available_at}', EXCLUDED.payload_json->'available_at')
    ELSE temporal_self_event.payload_json END,
  salience = CASE WHEN {_W} THEN COALESCE(EXCLUDED.salience, temporal_self_event.salience)
    ELSE temporal_self_event.salience END,
  ingested_at = CASE WHEN {_W} THEN now() ELSE temporal_self_event.ingested_at END
  WHERE (temporal_self_event.late_unfolded AND NOT EXCLUDED.late_unfolded) OR {_W} OR {_M}
""".replace("{_P}", _REVISED_PAYLOAD).replace("{_W}", _REVISED).replace("{_M}", _MOVED)
# A re-fold after a reset folds a row that was stored late before: it is no longer unfolded.
# Every other conflict keeps the first row: an event is written once.
#
# Exceptions. choice_sitting, name_correction, who_told and autopilot_turn: see _REVISED. embodied_action (issue #4788): a drive that was already consequential (failed, timeout, ...)
# is stored from its first row. A camera witness or a later terminal outcome lands later (sql-writer folds it in and
# moves stored_at, so the adapter emits the same event id again). When a data field differs (_REVISED; never the label),
# the stored label, verdict, payload and salience take the new values (salience only when the new row carries one:
# the chronicle never re-scores a stored id, so a revision arrives NULL and keeps the stored salience), the replaced words are appended to
# payload.supersedes, and ingested_at moves to now, so GET /temporal-self/now (which reads "new since you last looked"
# by ingested_at) shows the drive again. now.now_label prefixes such a row "revised: ", so the second showing reads
# as the same drive revised, not a second drive. A refold of the same row changes nothing (the fields are equal), so
# it never resurfaces. occurred_at and the id stay.
UPSERT_ARC_SQL = """
INSERT INTO temporal_self_arc (arc_id, day_id, kind, subject_ref, began_at, ended_at, status,
  attention_returns, arc_json, updated_at)
VALUES (%(arc_id)s, %(day_id)s, %(kind)s, %(subject_ref)s, %(began_at)s, %(ended_at)s, %(status)s,
  %(attention_returns)s, %(arc_json)s::jsonb, %(now)s)
ON CONFLICT (arc_id) DO UPDATE SET day_id = EXCLUDED.day_id, kind = EXCLUDED.kind,
  subject_ref = EXCLUDED.subject_ref, began_at = EXCLUDED.began_at, ended_at = EXCLUDED.ended_at,
  status = EXCLUDED.status, attention_returns = EXCLUDED.attention_returns, arc_json = EXCLUDED.arc_json,
  updated_at = EXCLUDED.updated_at
"""
UPSERT_DAY_SQL = """
INSERT INTO temporal_self_day (day_id, closed_at, day_json, stored_at)
VALUES (%(day_id)s, %(closed_at)s, %(day_json)s::jsonb, %(now)s)
ON CONFLICT (day_id) DO UPDATE SET closed_at = EXCLUDED.closed_at, day_json = EXCLUDED.day_json,
  stored_at = EXCLUDED.stored_at
"""
UPSERT_PROJECTION_SQL = """
INSERT INTO temporal_self_projection (projection_id, generated_at, projection_json, created_at)
VALUES (%(id)s, %(generated_at)s, %(json)s::jsonb, %(now)s)
ON CONFLICT (projection_id) DO UPDATE SET generated_at = EXCLUDED.generated_at,
  projection_json = EXCLUDED.projection_json, created_at = EXCLUDED.created_at
"""
UPSERT_CURSOR_SQL = """
INSERT INTO temporal_self_cursor (source_kind, last_occurred_at, last_source_ref, updated_at)
VALUES (%(kind)s, %(at)s, %(ref)s, %(now)s)
ON CONFLICT (source_kind) DO UPDATE SET last_occurred_at = EXCLUDED.last_occurred_at,
  last_source_ref = EXCLUDED.last_source_ref, updated_at = EXCLUDED.updated_at
"""
UPSERT_STATE_SQL = """
INSERT INTO temporal_self_state (state_id, watermark, origin, reducer_version, state_gz, updated_at)
VALUES (%(id)s, %(watermark)s, %(origin)s, %(version)s, %(gz)s, %(now)s)
ON CONFLICT (state_id) DO UPDATE SET watermark = EXCLUDED.watermark, origin = EXCLUDED.origin,
  reducer_version = EXCLUDED.reducer_version, state_gz = EXCLUDED.state_gz, updated_at = EXCLUDED.updated_at
"""


def stored_payload(e: TemporalSelfEventV1) -> dict:
    """``payload_json`` as stored: the event's payload plus ``ended_at`` and ``privacy_class``."""
    return dict(e.payload, ended_at=e.ended_at.isoformat() if e.ended_at else None, privacy_class=e.privacy_class)


def stored_shape(e: TemporalSelfEventV1) -> dict:
    """The row shape the magnitude rules (orion/temporal_self/now.py) read, for a new event."""
    payload = stored_payload(e)
    return {"occurred_at": e.occurred_at, "verdict": e.verdict, "payload": payload,
            "surprise_nats": stored_payload_surprise(payload)}


def event_row(e: TemporalSelfEventV1, *, late: bool = False, salience: Optional[float] = None) -> dict:
    payload = stored_payload(e)
    return {
        "event_id": e.event_id, "day_id": e.day_id, "occurred_at": e.occurred_at,
        "source_kind": e.source_kind, "source_table": e.source_table, "source_ref": e.source_ref,
        "correlation_id": e.correlation_id, "subject_ref": e.subject_ref, "related_refs": list(e.related_refs),
        "label": e.label, "verdict": e.verdict,
        "payload": json.dumps(payload, default=str),
        "late": late,
        # Orion's now (integration patch 1): NULL unless the kind declares a magnitude and has 20 past
        # events (salience), or the source carried a real prediction's surprisal (surprise_nats).
        "salience": salience,
        "surprise_nats": stored_payload_surprise(payload),
    }


def window_event_rows(w: WindowWrite) -> list[dict]:
    """The window's event rows in event_id order, which is the order they are stored in.

    Never in source order (#3458): a dream cycle's hypotheses come back dream arm first, then control, and rows of
    one cycle share occurred_at, so source-order inserts let anyone who can read the table recover the blinded arm
    from physical row order. event_id carries the random hypothesis id, so this order says nothing about the arm."""
    rows = ([event_row(e, salience=w.salience.get(e.event_id)) for e in w.events]
            + [event_row(e, late=True, salience=w.salience.get(e.event_id)) for e in w.late_events]
            + [event_row(e, late=True, salience=w.salience.get(e.event_id)) for e in w.revisions])
    return sorted(rows, key=lambda r: r["event_id"])


def arc_row(a: TemporalSelfArcV1, now: datetime) -> dict:
    return {
        "arc_id": a.arc_id, "day_id": a.day_id, "kind": a.kind, "subject_ref": a.subject_ref,
        "began_at": a.began_at, "ended_at": a.ended_at, "status": a.status,
        "attention_returns": a.attention_returns, "arc_json": a.model_dump_json(), "now": now,
    }


def cursor_rows(state: TemporalSelfStateV1, watermark: datetime, now: datetime) -> list[dict]:
    """``state.cursors`` holds ``<iso>|<ref>`` per source kind (``arcs.fold``)."""
    rows = [{"kind": READ_WATERMARK, "at": watermark, "ref": None, "now": now}]
    for kind, raw in sorted(state.cursors.items()):
        at, _, ref = raw.partition("|")
        rows.append({"kind": kind, "at": datetime.fromisoformat(at), "ref": ref or None, "now": now})
    return rows


def pack_state(state: TemporalSelfStateV1) -> bytes:
    return gzip.compress(state.model_dump_json().encode(), compresslevel=6, mtime=0)


def unpack_state(raw: bytes) -> TemporalSelfStateV1:
    return TemporalSelfStateV1.model_validate_json(gzip.decompress(bytes(raw)))


# The look behind each finding that says it was independent, as it is graded now.
GUARD_LOOKS_SQL = """
SELECT f.finding_id, l.look_id, l.independent, l.grading_json
FROM exploration_finding f LEFT JOIN scout_look l ON l.look_id = f.look_id WHERE f.finding_id = ANY(%(ids)s)
"""


class ChronicleStore:
    def __init__(self, pool: Any) -> None:
        self._pool = pool
        self.refused: dict[str, str] = {}  # event id -> why this process does not store it

    async def load_state(self) -> LoadedState:
        async with self._pool.connection() as conn:
            row = await (await conn.execute(
                "SELECT watermark, origin, state_gz FROM temporal_self_state WHERE state_id = %(id)s",
                {"id": STATE_ID})).fetchone()
        if row is None:
            return LoadedState(None, None)
        try:
            return LoadedState(unpack_state(row["state_gz"]), row["watermark"], row["origin"])
        except Exception as exc:  # noqa: BLE001 - tolerant loader: a stale row must not crash-loop
            logger.warning("temporal_self_state_invalid watermark=%s", row["watermark"], exc_info=True)
            return LoadedState(None, row["watermark"], row["origin"], error=f"{type(exc).__name__}: {str(exc)[:200]}")

    async def stored_available(self, event_ids: Iterable[str]) -> dict[str, datetime]:
        """Already-stored events -> the available time they were stored with (ended_at, else
        occurred_at; a street event's or office session's ``available_at`` when later, the same rule as
        ``arcs.event_available_at``). Absent ids were never stored (the late probe's test)."""
        ids = sorted(set(event_ids))
        if not ids:
            return {}
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT event_id, occurred_at, source_kind, payload_json->>'ended_at' AS ended_at, "
                "payload_json->>'available_at' AS written FROM temporal_self_event "
                "WHERE event_id = ANY(%(ids)s)", {"ids": ids})).fetchall()
        out: dict[str, datetime] = {}
        for r in rows:
            t = datetime.fromisoformat(r["ended_at"]) if r["ended_at"] else r["occurred_at"]
            if r["source_kind"] in AVAILABLE_AT_KINDS and r["written"]:
                t = max(t, datetime.fromisoformat(r["written"]))
            out[r["event_id"]] = t
        return out

    async def deferrals(self, lo: datetime, hi: datetime) -> list[TemporalSelfEventV1]:
        """Stored visual deferrals in ``[lo, hi]`` (the body summary's ``thermal_refusals``)."""
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT event_id, day_id, occurred_at, source_table, source_ref, verdict, payload_json "
                "FROM temporal_self_event WHERE source_kind = 'visual_deferral' AND occurred_at >= %(lo)s "
                "AND occurred_at <= %(hi)s", {"lo": lo, "hi": hi})).fetchall()
        out = []
        for r in rows:
            payload = {k: v for k, v in (r["payload_json"] or {}).items() if k not in ("ended_at", "privacy_class")}
            out.append(TemporalSelfEventV1(
                event_id=r["event_id"], day_id=r["day_id"], occurred_at=r["occurred_at"], source_kind="visual_deferral",
                source_table=r["source_table"] or "reverie_visual_attempt", source_ref=r["source_ref"] or "",
                verdict=r["verdict"], payload=payload))
        return out

    async def allowed(self, events: list[TemporalSelfEventV1]) -> list[TemporalSelfEventV1]:
        """The events that may be stored. Asked before a window is folded: a refused row is never stored, so the late probe finds it
        again at each step, and without this it would be folded and counted as late each time."""
        if not events:
            return events
        async with self._pool.connection() as conn, conn.cursor() as cur:
            refused = await self._refused(cur, events)
        return [e for e in events if e.event_id not in refused]

    async def _refused(self, cur: Any, events: list[TemporalSelfEventV1]) -> dict[str, str]:
        """Rows that may not be stored (orion/temporal_self/sentinel_guard.py) -> why. The window goes on without them: raising would
        stop the chronicle for every organ, at the same window, for ever. Each one is an error in the log and a count in /health, until
        its look shows what it claims."""
        claimed = {str(e.payload.get("finding_id")): e.event_id for e in events
                   if e.source_kind == FINDING_KIND and e.payload.get("independent") not in (None, False)}
        looks: dict[str, dict] = {}
        if claimed:
            await cur.execute(GUARD_LOOKS_SQL, {"ids": sorted(claimed)})
            looks = {r["finding_id"]: r for r in await cur.fetchall() if r["look_id"] is not None}
        out = {e.event_id: why for e in events
               if (why := refusal(e.source_kind, e.payload, looks.get(str(e.payload.get("finding_id"))))) is not None}
        for event_id, why in out.items():
            if event_id not in self.refused:
                logger.error("temporal_self_event_refused event_id=%s reason=%s", event_id, why)
        for e in events:
            self.refused.pop(e.event_id, None)
        self.refused.update(out)
        return out

    async def commit_window(self, w: WindowWrite) -> None:
        now = w.now or w.watermark
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                    await cur.execute("SELECT watermark FROM temporal_self_state WHERE state_id = %(id)s FOR UPDATE",
                                      {"id": STATE_ID})
                    held = await cur.fetchone()
                    stored = held["watermark"] if held else None
                    if stored != w.expected_prev:
                        raise StaleWriterError(f"stored watermark {stored} != expected {w.expected_prev}")
                    refused = await self._refused(cur, [*w.events, *w.late_events, *w.revisions])
                    rows = [r for r in window_event_rows(w) if r["event_id"] not in refused]
                    if rows:
                        await cur.executemany(INSERT_EVENT_SQL, rows)
                    if w.arcs:
                        await cur.executemany(UPSERT_ARC_SQL, [arc_row(a, now) for a in w.arcs])
                    if w.days:
                        await cur.executemany(UPSERT_DAY_SQL, [
                            {"day_id": d.day_id, "closed_at": d.closed_at, "day_json": d.model_dump_json(), "now": now}
                            for d in w.days])
                    await cur.execute(UPSERT_PROJECTION_SQL, {
                        "id": PROJECTION_ID, "generated_at": w.frame.as_of, "json": w.frame.model_dump_json(), "now": now})
                    await cur.executemany(UPSERT_CURSOR_SQL, cursor_rows(w.state, w.watermark, now))
                    await cur.execute(UPSERT_STATE_SQL, {
                        "id": STATE_ID, "watermark": w.watermark, "origin": w.origin or w.watermark,
                        "version": w.state.schema_version,
                        "gz": w.state_gz if w.state_gz is not None else pack_state(w.state), "now": now})

    async def retention(self, now: datetime, *, event_days: int, arc_days: int, day_days: int) -> dict[str, int]:
        """Delete past each retention horizon. Covers every row in temporal_self_event, including
        the regulate node's arousal transitions (which had no retention job before this)."""
        out: dict[str, int] = {}
        async with self._pool.connection() as conn:
            for name, sql, days in (
                ("event", "DELETE FROM temporal_self_event WHERE occurred_at < %(cut)s", event_days),
                ("arc", "DELETE FROM temporal_self_arc WHERE status = 'closed' AND coalesce(ended_at, began_at) < %(cut)s", arc_days),
                ("day", "DELETE FROM temporal_self_day WHERE closed_at < %(cut)s", day_days),
                # Orion's now: reads and uses live as long as the experiences they name.
                ("experience_shown", "DELETE FROM experience_shown WHERE shown_at < %(cut)s", event_days),
                ("experience_use", "DELETE FROM experience_use WHERE cited_at < %(cut)s", event_days),
            ):
                cur = await conn.execute(sql, {"cut": now - timedelta(days=days)})
                out[name] = cur.rowcount
        return out

    # --- reads for the routes ------------------------------------------------------------------

    async def frame(self) -> Optional[dict]:
        async with self._pool.connection() as conn:
            row = await (await conn.execute(
                "SELECT projection_json FROM temporal_self_projection WHERE projection_id = %(id)s",
                {"id": PROJECTION_ID})).fetchone()
        return row["projection_json"] if row else None

    async def frame_with_company(self, now: Optional[datetime] = None) -> Optional[dict]:
        """The stored frame, with who is at a room camera now on its open company arcs (the visit row,
        rewritten every minute; the frame is up to a chronicle step old). Fail-open: without the visit
        rows the frame is served as stored, and an open arc says "Someone" as before."""
        frame = await self.frame()
        if not isinstance(frame, dict) or not any(
                isinstance(a, dict) and a.get("kind") == "company" and a.get("status") == "open"
                for a in [*(frame.get("arcs_today") or []), *(frame.get("active_by_kind") or {}).values()]):
            return frame
        try:
            async with self._pool.connection() as conn:
                rows = await (await conn.execute(OPEN_VISITS_SQL)).fetchall()
            return label_open_company(frame, current_visits(rows, now or datetime.now(timezone.utc)))
        except Exception as exc:  # noqa: BLE001 - who is there is an extra; the day frame is not
            logger.warning("temporal_self_company_who_failed error=%s: %s", type(exc).__name__, exc)
            return frame

    async def day(self, day_id: str) -> Optional[dict]:
        async with self._pool.connection() as conn:
            row = await (await conn.execute(
                "SELECT day_json FROM temporal_self_day WHERE day_id = %(d)s", {"d": day_id})).fetchone()
        return row["day_json"] if row else None

    async def arc(self, arc_id: str) -> Optional[dict]:
        """One arc by id, any day still retained (orion/refs.py kind ``arc``)."""
        async with self._pool.connection() as conn:
            row = await (await conn.execute(
                "SELECT arc_json FROM temporal_self_arc WHERE arc_id = %(a)s", {"a": arc_id})).fetchone()
        return row["arc_json"] if row else None

    async def arcs(self, day_id: str, kind: Optional[str] = None, limit: int = 500) -> list[dict]:
        sql = "SELECT arc_json FROM temporal_self_arc WHERE day_id = %(d)s"
        params: dict = {"d": day_id, "limit": limit}
        if kind:
            sql += " AND kind = %(k)s"
            params["k"] = kind
        sql += " ORDER BY began_at, arc_id LIMIT %(limit)s"
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(sql, params)).fetchall()
        return [r["arc_json"] for r in rows]

    async def cursors(self) -> list[dict]:
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT source_kind, last_occurred_at, last_source_ref, updated_at FROM temporal_self_cursor "
                "ORDER BY source_kind")).fetchall()
        return [dict(r) for r in rows]

    async def late_counts(self, since: datetime) -> dict[str, int]:
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(
                "SELECT source_kind, count(*) AS n FROM temporal_self_event WHERE late_unfolded "
                "AND ingested_at >= %(since)s GROUP BY source_kind ORDER BY source_kind", {"since": since})).fetchall()
        return {r["source_kind"]: int(r["n"]) for r in rows}

    # --- Orion's now (integration patch 1) -------------------------------------------------------

    async def magnitude_history(self, kind: str, since: datetime) -> list[dict]:
        """Stored-shape rows of one kind since ``since`` (the salience history, read once per kind)."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                rows = await (await conn.execute(
                    "SELECT event_id, occurred_at, verdict, payload_json, surprise_nats FROM temporal_self_event "
                    "WHERE source_kind = %(k)s AND occurred_at >= %(since)s", {"k": kind, "since": since})).fetchall()
        return [{"event_id": r["event_id"], "occurred_at": r["occurred_at"], "verdict": r["verdict"],
                 "payload": r["payload_json"] or {}, "surprise_nats": r["surprise_nats"]} for r in rows]


# Inside a kind, a row the store revised (payload.supersedes, embodied_action only, issue #4788) ranks first: it is
# only a candidate when the revision is newer than the reader's since, so the reader has not seen it. Without this a
# late witness on an old drive (first-store salience kept, never re-scored: issue #4841) is pushed out of the
# per-kind cut by two newer drives with higher salience (PR #4797 review, question 4). now._kind_key uses the same
# order. ranked_at: when the row became news, occurred_at except a revised row's revision time (ingested_at).
# Issue #4876 option D: a review memory seats once per pull request (the latest round in this window). Earlier
# rounds stay stored. The filter runs before rk and kind_total, so a busy PR does not look like many memories.
# Latest: higher round_index, then later occurred_at, then greater event_id. A row with no pr_number is kept.
_REVIEW_ROUND = (
    "CASE WHEN (e.payload_json->>'round_index') ~ '^[0-9]+$' "
    "THEN (e.payload_json->>'round_index')::int ELSE 0 END"
)
_REVIEW_ROUND_N = _REVIEW_ROUND.replace("e.", "n.")
_LATEST_REVIEW_PER_PR = f"""
    AND NOT (
      e.source_kind = 'body_change_review'
      AND COALESCE(e.payload_json->>'pr_number', '') <> ''
      AND EXISTS (
        SELECT 1 FROM temporal_self_event n
        WHERE n.source_kind = 'body_change_review'
          AND n.ingested_at > %(since)s AND n.ingested_at <= %(as_of)s
          AND n.payload_json->>'pr_number' = e.payload_json->>'pr_number'
          AND ({_REVIEW_ROUND_N}, n.occurred_at, n.event_id)
              > ({_REVIEW_ROUND}, e.occurred_at, e.event_id)
      )
    )"""
# A feeling is shown once: as the noticed feeling when it reached a run or a chat, else as the change itself. A reader that is not
# shown noticed feelings (%(own)s: held, its own, or the switch is off) sees the change as before.
_ONE_LINE_A_FEELING = """
    AND NOT (e.source_kind = 'feeling_noticed' AND NOT COALESCE(e.payload_json->'reached' @> '[{}]', false))
    AND NOT (e.source_kind = 'feeling_transition' AND 'feeling_noticed' <> ALL(%(own)s) AND EXISTS (
      SELECT 1 FROM temporal_self_event f WHERE f.event_id = 'feeling_noticed:' || e.source_ref
        AND f.payload_json->'reached' @> '[{}]'))"""
NOW_CANDIDATES_SQL = f"""
SELECT event_id, source_kind, occurred_at, label, verdict, related_refs, payload_json, salience, surprise_nats,
  source_ref, correlation_id, subject_ref, kind_total, ranked_at
FROM (
  SELECT e.event_id, e.source_kind, e.occurred_at, e.label, e.verdict, e.related_refs, e.payload_json,
    e.salience, e.surprise_nats, e.source_ref, e.correlation_id, e.subject_ref, r.ranked_at,
    row_number() OVER (PARTITION BY e.source_kind
                       ORDER BY CASE WHEN jsonb_typeof(e.payload_json->'supersedes') = 'array'
                                     AND jsonb_array_length(e.payload_json->'supersedes') > 0 THEN 0 ELSE 1 END,
                                e.salience DESC NULLS LAST, r.ranked_at DESC, e.event_id) AS rk,
    count(*) OVER (PARTITION BY e.source_kind) AS kind_total
  FROM temporal_self_event e
  CROSS JOIN LATERAL (SELECT CASE WHEN e.payload_json->'supersedes' IS NOT NULL
                                  THEN GREATEST(e.occurred_at, e.ingested_at) ELSE e.occurred_at END AS ranked_at) r
  WHERE e.ingested_at > %(since)s AND e.ingested_at <= %(as_of)s AND e.source_kind <> ALL(%(own)s)
  {_LATEST_REVIEW_PER_PR}{_ONE_LINE_A_FEELING}
) x WHERE rk <= %(per_kind)s
"""
# Held-concern rows (#3783): other organs' rows in (lo, as_of] whose own ids equal one of the reader's held keys
# (orion.temporal_self.now.held_lookup), newest first. Exact equality only; build_now re-checks which ref matched.
NOW_HELD_SQL = f"""
SELECT e.event_id, e.source_kind, e.occurred_at, e.label, e.verdict, e.related_refs, e.payload_json,
  e.salience, e.surprise_nats, e.source_ref, e.correlation_id, e.subject_ref,
  e.ingested_at <= %(window_lo)s AS before_window
FROM temporal_self_event e
WHERE e.ingested_at > %(lo)s AND e.ingested_at <= %(as_of)s AND e.source_kind <> ALL(%(own)s)
  AND (e.event_id = ANY(%(keys)s) OR e.source_ref = ANY(%(keys)s) OR e.correlation_id = ANY(%(keys)s)
       OR e.subject_ref = ANY(%(keys)s) OR e.related_refs && %(keys)s::text[])
  {_ONE_LINE_A_FEELING}
ORDER BY e.occurred_at DESC, e.event_id
LIMIT %(limit)s
"""
NOW_ARC_SUBJECTS_SQL = "SELECT arc_id, subject_ref FROM temporal_self_arc WHERE arc_id = ANY(%(ids)s)"
# Pinned now rows (Prime hunger, integration Part B): by id, other organs' kinds only.
NOW_BY_ID_SQL = """
SELECT e.event_id, e.source_kind, e.occurred_at, e.label, e.verdict, e.related_refs, e.payload_json,
  e.salience, e.surprise_nats, e.source_ref, e.correlation_id, e.subject_ref
FROM temporal_self_event e
WHERE e.event_id = ANY(%(ids)s) AND e.source_kind <> ALL(%(own)s)
"""
# Prime hunger's surprise need (shared bet primitives B0): other organs' uncited experiences in (lo, as_of] whose
# surprise is an outcome surprisal (a kind in %(outcome_kinds)s, or payload surprise_kind = 'surprisal';
# orion.prime.hunger.is_outcome_surprisal) of at least %(bar)s nats (ln 10). The two-pass cap runs in Python
# (orion.prime.hunger.pick_surprises); %(scan)s only bounds the read. skipped: rows in the window that carry surprise
# but are not outcome surprisals (KL act closes, the cooling act), counted for the log line, never read.
# coalesce: a row with no surprise_kind key must read FALSE, not NULL, or NOT (...) drops it from the skipped count.
# The rule itself is orion.prime.hunger HUNGER_COUNTS_SQL and HUNGER_USED_SQL: app/relief_store.py reads the same text.
# While ACT_CONSEQUENCE_READERS_LIVE is False (ships False), HUNGER_HELD_OUTPUT_USED holds output_used and no-signal acts.
# When the switch is on, SQL still holds no-signal acts and hunger_inputs_body applies the citing-organ gate to output_used.
HUNGER_SURPRISES_SQL = f"""
SELECT e.event_id, e.source_kind, e.occurred_at, e.label, e.verdict, e.payload_json, e.surprise_nats
FROM temporal_self_event e
WHERE e.occurred_at > %(lo)s AND e.occurred_at <= %(as_of)s AND e.surprise_nats >= %(bar)s
  AND e.source_kind <> ALL(%(own)s) AND {HUNGER_COUNTS_SQL}
  -- output_used accepts arc cites and still refuses seed (#4120); that is a different consumer.
  AND NOT EXISTS (SELECT 1 FROM experience_use u WHERE u.event_id = e.event_id AND {HUNGER_USED_SQL})
ORDER BY e.surprise_nats DESC, e.occurred_at DESC
LIMIT %(scan)s
"""
# SENTINEL_COUNTS_SQL (orion.prime.hunger.sentinel_counts): an unusual change a sentinel saw counts only with SENTINEL_HUNGER_ROAD open
# and the row's independent true; relief_store SURPRISE_SQL holds the same condition. sentinel: the ones held back.
# Skip counts for the log line (Orion's review of #4086, question 6): rows that carry surprise but are not outcome
# surprisals, and Prime's own thought act's outcome surprisals (after the act-surprise switch they are 'surprisal'
# rows dropped by NOT HUNGER_OWN_THOUGHT; before it they are KL rows inside the first count).
HUNGER_SKIPPED_SQL = f"""
SELECT count(*) FILTER (WHERE NOT {HUNGER_OUTCOME}) AS not_surprisal,
  count(*) FILTER (WHERE {HUNGER_OUTCOME} AND {HUNGER_OWN_THOUGHT}) AS own_thought,
  count(*) FILTER (WHERE {HUNGER_OUTCOME} AND {HUNGER_OWN_PURSUIT}) AS own_pursuit,
  count(*) FILTER (WHERE {HUNGER_OUTCOME} AND NOT {HUNGER_OWN_THOUGHT} AND {HUNGER_HELD_OUTPUT_USED})
    AS output_used,
  count(*) FILTER (WHERE {HUNGER_OUTCOME} AND NOT {SENTINEL_COUNTS_SQL}) AS sentinel
FROM temporal_self_event e
WHERE e.occurred_at > %(lo)s AND e.occurred_at <= %(as_of)s AND e.surprise_nats IS NOT NULL
  AND e.source_kind <> ALL(%(own)s)
"""
HUNGER_SCAN_LIMIT = 500
# Prime hunger's connection need: Juniper's own messages to Orion in Hub (chat_history_log.created_at is UTC
# without a zone, as the chronicle's chat_turn source reads it).
HUNGER_JUNIPER_SQL = f"""
SELECT id, created_at AT TIME ZONE 'UTC' AS at, prompt
FROM chat_history_log
WHERE source = 'hub_orion' AND btrim(coalesce(prompt, '')) <> '' AND {speaker_is_juniper_sql()}
  AND created_at >= (%(lo)s::timestamptz AT TIME ZONE 'UTC')
ORDER BY created_at
"""
HUNGER_CHAT_EVENT_SQL = """
SELECT event_id FROM temporal_self_event WHERE source_kind = 'chat_turn' AND source_ref = %(ref)s LIMIT 1
"""
# The organ's cursor (#3498): the cut-off of its newest CLOSED read that advances the cursor. A read is closed by
# POST /temporal-self/now/use (zero or more cites); an unclosed read (the model never saw it) never moves it, so the
# next read offers the same rows again. max() over closed rows: closing an older read never moves it backwards.
LAST_SHOWN_SQL = ("SELECT max(shown_at) AS at FROM experience_shown"
                  " WHERE reader_organ = %(o)s AND advances_cursor AND closed_at IS NOT NULL")
INSERT_SHOWN_SQL = """
INSERT INTO experience_shown (shown_id, reader_organ, reader_run_ref, event_ids, since, shown_at, advances_cursor)
VALUES (%(shown_id)s, %(reader_organ)s, %(reader_run_ref)s, %(event_ids)s, %(since)s, %(shown_at)s, %(advances_cursor)s)
"""
# The same row with the seats that a stored link gave (orion/way_round/seats.py). Only while WAY_ROUND_SEATS_ENABLED is on.
INSERT_SHOWN_SEATS_SQL = INSERT_SHOWN_SQL.replace("advances_cursor)\nVALUES", "advances_cursor, about_seats)\nVALUES").replace(
    "%(advances_cursor)s)", "%(advances_cursor)s, %(about_seats)s)")
# Whether this read's list was shuffled, and the order it was shown in (issue #5155, A7). Its own table, which
# orion_readonly is never granted: the order alone would give a shuffled read away.
INSERT_SHUFFLE_SQL = """
INSERT INTO experience_shown_shuffle (shown_id, shuffled, share, shown_order, pinned_ids, held_ids, drawn_at)
VALUES (%(shown_id)s, %(shuffled)s, %(share)s, %(shown_order)s, %(pinned_ids)s, %(held_ids)s, %(at)s)
"""
SHOWN_BY_ID_SQL = "SELECT shown_id, reader_organ, event_ids, shown_at FROM experience_shown WHERE shown_id = %(s)s"
# The same row, locked: concurrent cite calls on one shown row are serialized, so the 3-cite cap holds.
SHOWN_FOR_UPDATE_SQL = SHOWN_BY_ID_SQL + " FOR UPDATE"
USED_FOR_SHOWN_SQL = "SELECT event_id FROM experience_use WHERE shown_id = %(s)s"
# Closing a read (#3498): the first close stamps it; a later close of the same row keeps the first time.
CLOSE_SHOWN_SQL = "UPDATE experience_shown SET closed_at = COALESCE(closed_at, %(at)s) WHERE shown_id = %(s)s"
# --- Prime's catch-up (orion/temporal_self/catchup.py) -------------------------------------------------------------
# Read is decided by event id: an episode is closed when a closed prime_catchup read listed it AND it has not been
# rewritten since (ingested_at moves on a revision, INSERT_EVENT_SQL), so a revised drive is offered again. Never
# LAST_SHOWN_SQL's max(shown_at): that would skip the 13th episode when 12 are closed.
_CATCHUP_CLOSED = """closed AS (
  SELECT u.id, max(s.shown_at) AS at
  FROM experience_shown s CROSS JOIN LATERAL unnest(s.event_ids) AS u(id)
  WHERE s.reader_organ = %(reader)s AND s.closed_at IS NOT NULL AND s.shown_at > %(lo)s
  GROUP BY u.id)"""
# The unread episodes, light (no label, no payload body). Closed review rounds come too: plan_stretch collapses the
# rounds of one pull request over read and unread together. lived_shown: the latest lived time already shown.
CATCHUP_ROWS_SQL = f"""
WITH {_CATCHUP_CLOSED}
SELECT event_id, source_kind, occurred_at, ingested_at, n_moved, n_formed, pr_number, round_index, reached, no_daily_limit, closed, lived_shown
FROM (
  SELECT e.event_id, e.source_kind, e.occurred_at, e.ingested_at,
    e.payload_json->'n_moved' AS n_moved, e.payload_json->'n_formed' AS n_formed,
    e.payload_json->'pr_number' AS pr_number, e.payload_json->'round_index' AS round_index,
    e.payload_json->'reached' AS reached, e.payload_json->'no_daily_limit' AS no_daily_limit,
    (c.at IS NOT NULL AND e.ingested_at <= c.at) AS closed,
    max(e.occurred_at) FILTER (WHERE c.at IS NOT NULL) OVER () AS lived_shown
  FROM temporal_self_event e LEFT JOIN closed c ON c.id = e.event_id
  WHERE e.ingested_at > %(lo)s AND e.ingested_at <= %(as_of)s AND e.source_kind = ANY(%(kinds)s)
) x WHERE NOT closed OR source_kind = 'body_change_review'
"""
# Inside each gap: sensing rows per kind (a curiosity run that neither moved nor formed anything is one), and the
# episodes an earlier thought was already shown.
CATCHUP_GAPS_SQL = f"""
WITH {_CATCHUP_CLOSED}
SELECT g.ord, e.source_kind, c.id IS NOT NULL AS already_read, count(*) AS n, max(e.occurred_at) AS last_at
FROM unnest(%(from)s::timestamptz[], %(to)s::timestamptz[]) WITH ORDINALITY AS g(a, b, ord)
JOIN temporal_self_event e ON e.occurred_at > g.a AND e.occurred_at < g.b AND e.ingested_at <= %(as_of)s
  AND e.source_kind = ANY(%(kinds)s)
LEFT JOIN closed c ON c.id = e.event_id
WHERE e.source_kind = ANY(%(sensing)s) OR c.id IS NOT NULL
  OR (e.source_kind = %(split)s AND COALESCE((e.payload_json->>'n_moved')::numeric, 0)
                                    + COALESCE((e.payload_json->>'n_formed')::numeric, 0) <= 0)
GROUP BY 1, 2, 3
"""
# The floor: where the catch-up began. One empty, closed row written by the first read; nothing stored before it is
# ever offered. min(), so a later close never moves it forward.
CATCHUP_FLOOR_ID = "prime_catchup_floor"
CATCHUP_FLOOR_SQL = "SELECT min(shown_at) AS at FROM experience_shown WHERE reader_organ = %(reader)s"
INSERT_CATCHUP_FLOOR_SQL = """
INSERT INTO experience_shown (shown_id, reader_organ, event_ids, since, shown_at, advances_cursor, closed_at)
VALUES (%(shown_id)s, %(reader)s, '{}', %(at)s, %(at)s, false, %(at)s)
ON CONFLICT (shown_id) DO NOTHING
"""
# Integration patch 7d (POST /temporal-self/arcs/use): the arcs' evidence refs, and the experiences behind them
# (exact match on source_table || ':' || source_ref; split at the first ':' so the pair compares column by column).
ARC_EVIDENCE_SQL = """
SELECT arc_id, CASE WHEN jsonb_typeof(arc_json->'evidence_refs') = 'array'
                    THEN arc_json->'evidence_refs' ELSE '[]'::jsonb END AS evidence_refs
FROM temporal_self_arc WHERE arc_id = ANY(%(ids)s)
"""
EVENTS_BY_REF_SQL = """
SELECT e.event_id, e.source_table || ':' || e.source_ref AS ref, e.occurred_at
FROM temporal_self_event e
JOIN unnest(%(tables)s::text[], %(refs)s::text[]) AS k(t, r) ON e.source_table = k.t AND e.source_ref = k.r
"""
# The arc read's shown row: written closed and never moving a cursor; a retry of the same decision (same shown_id)
# keeps the first row.
INSERT_ARC_SHOWN_SQL = """
INSERT INTO experience_shown (shown_id, reader_organ, reader_run_ref, event_ids, since, shown_at, advances_cursor)
VALUES (%(shown_id)s, %(reader_organ)s, %(reader_run_ref)s, %(event_ids)s, %(shown_at)s, %(shown_at)s, false)
ON CONFLICT (shown_id) DO NOTHING
"""
INSERT_USE_SQL = """
INSERT INTO experience_use (use_id, event_id, citing_organ, citing_ref, shown_id, cited_at, citing_act_id)
VALUES (%(use_id)s, %(event_id)s, %(citing_organ)s, %(citing_ref)s, %(shown_id)s, %(cited_at)s, %(citing_act_id)s)
ON CONFLICT (use_id) DO NOTHING
"""


def _now_row(r: Any) -> dict:
    """One temporal_self_event row in build_now's candidate shape (orion.temporal_self.now.build_now)."""
    return {"event_id": r["event_id"], "source_kind": r["source_kind"], "occurred_at": r["occurred_at"],
            "label": r["label"], "verdict": r["verdict"], "related_refs": list(r["related_refs"] or []),
            "payload": r["payload_json"] or {}, "salience": r["salience"], "surprise_nats": r["surprise_nats"],
            "source_ref": r.get("source_ref"), "correlation_id": r.get("correlation_id"),
            "subject_ref": r.get("subject_ref"), "ranked_at": r.get("ranked_at")}


class ExperienceStore:
    """``experience_shown`` / ``experience_use`` and the now's reads (manual_migration_experience_now_v1.sql)."""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    async def last_shown(self, organ: str) -> Optional[datetime]:
        async with self._pool.connection() as conn:
            row = await (await conn.execute(LAST_SHOWN_SQL, {"o": organ})).fetchone()
        return row["at"] if row else None

    async def candidates(self, *, since: datetime, as_of: datetime, own_kinds: Iterable[str],
                         per_kind: int) -> tuple[list[dict], int]:
        """At most ``per_kind`` rows per source kind (by salience, then newest), ingested in
        ``(since, as_of]``, of kinds other than ``own_kinds``; and how many rows matched in all."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                rows = await (await conn.execute(NOW_CANDIDATES_SQL, {
                    "since": since, "as_of": as_of, "own": sorted(own_kinds), "per_kind": per_kind})).fetchall()
        totals: dict[str, int] = {}
        out = []
        for r in rows:
            totals[r["source_kind"]] = int(r["kind_total"])
            out.append({**_now_row(r), "kind_total": int(r["kind_total"])})
        return out, sum(totals.values())

    async def arc_subjects(self, arc_ids: Iterable[str]) -> dict[str, str]:
        """arc_id -> subject_ref for the held arcs (#3783), so a row on a held arc's subject counts as held."""
        ids = sorted({str(i) for i in arc_ids if str(i).strip()})
        if not ids:
            return {}
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(NOW_ARC_SUBJECTS_SQL, {"ids": ids})).fetchall()
        return {str(r["arc_id"]): str(r["subject_ref"]) for r in rows if r["subject_ref"]}

    async def held_candidates(self, *, keys: Iterable[str], lo: datetime, as_of: datetime, own_kinds: Iterable[str],
                              window_lo: Optional[datetime] = None, limit: int = 50) -> list[dict]:
        """Other organs' rows in ``(lo, as_of]`` whose own ids equal one of ``keys`` (#3783), newest first; each
        says whether it landed before the read's own window (``before_window``: ingested at or before ``window_lo``)."""
        ks = sorted({str(k) for k in keys if str(k).strip()})
        if not ks:
            return []
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                rows = await (await conn.execute(NOW_HELD_SQL, {
                    "keys": ks, "lo": lo, "as_of": as_of, "own": sorted(own_kinds), "limit": int(limit),
                    "window_lo": window_lo or lo})).fetchall()
        return [{**_now_row(r), "before_window": bool(r["before_window"])} for r in rows]

    async def by_id(self, event_ids: Iterable[str], *, own_kinds: Iterable[str]) -> list[dict]:
        """Rows by event id (other organs' kinds only), in the candidates' shape: a reader's pinned items."""
        ids = sorted({str(i) for i in event_ids if str(i).strip()})
        if not ids:
            return []
        async with self._pool.connection() as conn:
            rows = await (await conn.execute(NOW_BY_ID_SQL, {"ids": ids, "own": sorted(own_kinds)})).fetchall()
        return [_now_row(r) for r in rows]

    async def hunger_inputs(self, *, lo: datetime, as_of: datetime, own_kinds: Iterable[str], bar: float,
                            outcome_kinds: Iterable[str], juniper_lo: datetime, sentinel_road: bool = False
                            ) -> tuple[list[dict], dict[str, int], list[dict], Optional[str]]:
        """(qualifying surprise rows by s, largest first, at most HUNGER_SCAN_LIMIT; skip counts
        {not_surprisal, own_thought, own_pursuit, output_used, sentinel}; Juniper's messages oldest first; the last message's chat_turn event id).
        Read only."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                args = {"lo": lo, "as_of": as_of, "own": sorted(own_kinds), "bar": float(bar),
                        "outcome_kinds": sorted(outcome_kinds), "scan": HUNGER_SCAN_LIMIT, "sentinel_road": bool(sentinel_road)}
                surprises = await (await conn.execute(HUNGER_SURPRISES_SQL, args)).fetchall()
                sk = await (await conn.execute(HUNGER_SKIPPED_SQL, args)).fetchone()
                skipped = {"not_surprisal": int(sk["not_surprisal"] or 0), "own_thought": int(sk["own_thought"] or 0),
                           "own_pursuit": int(sk["own_pursuit"] or 0),
                           "output_used": int(sk["output_used"] or 0), "sentinel": int(sk["sentinel"] or 0)}
                msgs = await (await conn.execute(HUNGER_JUNIPER_SQL, {"lo": juniper_lo})).fetchall()
                event_id = None
                if msgs:
                    row = await (await conn.execute(HUNGER_CHAT_EVENT_SQL, {"ref": str(msgs[-1]["id"])})).fetchone()
                    event_id = row["event_id"] if row else None
        return [dict(r) for r in surprises], skipped, [dict(r) for r in msgs], event_id

    async def act_citing_and_drops(self, *, as_of: datetime) -> tuple[list[dict], list[dict]]:
        """Citing-organ counts and output_used closes for Patch 3. Read only. Call only while the switch is on."""
        from datetime import timedelta

        from orion.act_consequence import CITING_BY_ACTOR_SQL, USE_DROP_CLOSES_SQL, citing_sql_params
        from orion.integration.organs import load_organs

        lo = as_of - timedelta(days=14)
        params = citing_sql_params(load_organs(), lo=lo, as_of=as_of)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                citing = await (await conn.execute(CITING_BY_ACTOR_SQL, params)).fetchall()
                closes = await (await conn.execute(USE_DROP_CLOSES_SQL, params)).fetchall()
        return [dict(r) for r in citing], [dict(r) for r in closes]

    async def catchup_floor(self, as_of: datetime) -> datetime:
        """Where the catch-up began (the first read writes it)."""
        async with self._pool.connection() as conn:
            row = await (await conn.execute(CATCHUP_FLOOR_SQL, {"reader": CATCHUP_READER_KEY})).fetchone()
            if row and row["at"] is not None:
                return row["at"]
            await conn.execute(INSERT_CATCHUP_FLOOR_SQL, {"shown_id": CATCHUP_FLOOR_ID, "reader": CATCHUP_READER_KEY,
                                                          "at": as_of})
            row = await (await conn.execute(CATCHUP_FLOOR_SQL, {"reader": CATCHUP_READER_KEY})).fetchone()
        return row["at"]

    async def catchup_rows(self, *, lo: datetime, as_of: datetime,
                           kinds: Iterable[str]) -> tuple[list[dict], Optional[datetime]]:
        """(light episode rows in plan_stretch's shape, the latest lived time already shown). Read only."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                rows = await (await conn.execute(CATCHUP_ROWS_SQL, {
                    "reader": CATCHUP_READER_KEY, "lo": lo, "as_of": as_of, "kinds": sorted(kinds)})).fetchall()
        out = [{"event_id": r["event_id"], "source_kind": r["source_kind"], "occurred_at": r["occurred_at"],
                "ingested_at": r["ingested_at"], "closed": bool(r["closed"]),
                "payload": {k: r[k] for k in ("n_moved", "n_formed", "pr_number", "round_index", "reached", "no_daily_limit")}} for r in rows]
        return out, (rows[0]["lived_shown"] if rows else None)

    async def catchup_gaps(self, spans: list[tuple[datetime, datetime]], *, lo: datetime, as_of: datetime,
                           episode_kinds: Iterable[str], sensing_kinds: Iterable[str], split_kind: str
                           ) -> dict[tuple[datetime, datetime], dict]:
        """span -> {sensing, already_read, last_sensing} (build_catchup's ``counts``). Read only."""
        if not spans:
            return {}
        sensing = sorted(sensing_kinds)
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                rows = await (await conn.execute(CATCHUP_GAPS_SQL, {
                    "reader": CATCHUP_READER_KEY, "lo": lo, "as_of": as_of, "from": [a for a, _ in spans],
                    "to": [b for _, b in spans], "kinds": sorted({*episode_kinds, *sensing}), "sensing": sensing,
                    "split": split_kind})).fetchall()
        out: dict[tuple[datetime, datetime], dict] = {}
        for r in rows:
            got = out.setdefault(spans[int(r["ord"]) - 1], {"sensing": {}, "already_read": 0, "last_sensing": None})
            if r["already_read"]:
                got["already_read"] += int(r["n"])
                continue
            got["sensing"][r["source_kind"]] = got["sensing"].get(r["source_kind"], 0) + int(r["n"])
            got["last_sensing"] = max(got["last_sensing"] or r["last_at"], r["last_at"])
        return out

    async def insert_shown(self, *, shown_id: str, reader_organ: str, reader_run_ref: Optional[str],
                           event_ids: list[str], since: datetime, shown_at: datetime,
                           advances_cursor: bool = True, pinned_ids: Optional[list[str]] = None,
                           held_ids: Optional[list[str]] = None, shuffled: Optional[bool] = None,
                           shuffle_share: float = 0.0, about_seats: Optional[dict[str, list[str]]] = None) -> None:
        """``about_seats``: which thing gave which row its seat; None or empty is not stored. ``shuffled``: the draw's answer, None when this read was not one that can be shuffled (no mark is stored). A
        read that drew keeps its order in the mark's table, and its ids here are sorted."""
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(INSERT_SHOWN_SEATS_SQL if about_seats else INSERT_SHOWN_SQL, {
                **({"about_seats": json.dumps(about_seats)} if about_seats else {}), "shown_id": shown_id, "reader_organ": reader_organ, "reader_run_ref": reader_run_ref,
                "event_ids": event_ids if shuffled is None else sorted(event_ids), "since": since, "shown_at": shown_at,
                "advances_cursor": advances_cursor})
            if shuffled is not None:
                await conn.execute(INSERT_SHUFFLE_SQL, {"shown_id": shown_id, "shuffled": shuffled,
                                                        "share": shuffle_share, "at": shown_at, "shown_order": event_ids,
                                                        "pinned_ids": pinned_ids or [], "held_ids": held_ids or []})

    async def record_cites(self, shown_id: str, decide: Callable[[dict, list[str]], Any],
                           closed_at: Optional[datetime] = None) -> Any:
        """One transaction: lock the shown row, read the uses already stored for it, let ``decide(shown,
        already_used)`` (orion.temporal_self.now.record_use) choose, insert its uses, and close the read
        (``closed_at``, first close wins; #3498: this is what moves the organ's cursor). None: no such row."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(SHOWN_FOR_UPDATE_SQL, {"s": shown_id})
                    shown = await cur.fetchone()
                    if shown is None:
                        return None
                    await cur.execute(USED_FOR_SHOWN_SQL, {"s": shown_id})
                    already = [r["event_id"] for r in await cur.fetchall()]
                    result = decide(dict(shown), already)
                    rows = [u.model_dump() for u in result.uses]
                    if rows:
                        await cur.executemany(INSERT_USE_SQL, rows)
                    await cur.execute(CLOSE_SHOWN_SQL, {"s": shown_id, "at": closed_at or datetime.now(timezone.utc)})
        return result

    async def arc_evidence(self, arc_ids: Iterable[str]) -> tuple[dict[str, list[str]], dict[str, tuple[str, datetime]]]:
        """(arc_id -> its evidence_refs, for the arcs that exist; "<table>:<ref>" -> (event_id, occurred_at) for every
        experience one of those refs names exactly). Read only."""
        ids = sorted({str(a) for a in arc_ids if str(a).strip()})
        if not ids:
            return {}, {}
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                arcs = {str(r["arc_id"]): [str(x) for x in (r["evidence_refs"] or [])]
                        for r in await (await conn.execute(ARC_EVIDENCE_SQL, {"ids": ids})).fetchall()}
                pairs = sorted({tuple(ref.split(":", 1)) for refs in arcs.values() for ref in refs
                                if ":" in ref and ref.split(":", 1)[0] and ref.split(":", 1)[1]})
                events: dict[str, tuple[str, datetime]] = {}
                if pairs:
                    rows = await (await conn.execute(EVENTS_BY_REF_SQL, {
                        "tables": [p[0] for p in pairs], "refs": [p[1] for p in pairs]})).fetchall()
                    events = {str(r["ref"]): (str(r["event_id"]), r["occurred_at"]) for r in rows}
        return arcs, events

    async def record_arc_use(self, *, shown_id: str, reader_organ: str, reader_run_ref: str, event_ids: list[str],
                             shown_at: datetime, decide: Callable[[dict, list[str]], Any]) -> Any:
        """One transaction: write the arc read's shown row (closed at once, never moving a cursor; kept as first
        written on a retry), lock it, let ``decide(shown, already_used)`` (orion.temporal_self.now.record_arc_use)
        choose against the STORED row, insert its uses (idempotent per (shown_id, event_id)), and close the row."""
        async with self._pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                    await cur.execute(INSERT_ARC_SHOWN_SQL, {
                        "shown_id": shown_id, "reader_organ": reader_organ, "reader_run_ref": reader_run_ref,
                        "event_ids": event_ids, "shown_at": shown_at})
                    await cur.execute(SHOWN_FOR_UPDATE_SQL, {"s": shown_id})
                    shown = await cur.fetchone()
                    await cur.execute(USED_FOR_SHOWN_SQL, {"s": shown_id})
                    already = [r["event_id"] for r in await cur.fetchall()]
                    result = decide(dict(shown), already)
                    rows = [u.model_dump() for u in result.uses]
                    if rows:
                        await cur.executemany(INSERT_USE_SQL, rows)
                    await cur.execute(CLOSE_SHOWN_SQL, {"s": shown_id, "at": shown_at})
        return result

    async def record_seats(self, *, shown_id: str, reader_organ: str, reader_run_ref: str, event_ids: list[str],
                           shown_at: datetime, about_seats: dict[str, list[str]]) -> None:
        """A closed showing that is written after the model was asked (the standing picture's run). A retry keeps the first row, and
        ``record_arc_use`` with the same id adds its uses to it."""
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(INSERT_SHOWN_SEATS_SQL.rstrip() + "\nON CONFLICT (shown_id) DO NOTHING", {
                "shown_id": shown_id, "reader_organ": reader_organ, "reader_run_ref": reader_run_ref, "event_ids": event_ids,
                "since": shown_at, "shown_at": shown_at, "advances_cursor": False, "about_seats": json.dumps(about_seats)})
            await conn.execute(CLOSE_SHOWN_SQL, {"s": shown_id, "at": shown_at})

    async def rate_inputs(self, lo: datetime, hi: datetime) -> tuple[dict[str, int], list[tuple[str, str, str]], dict[str, int]]:
        async with self._pool.connection() as conn:
            async with conn.transaction():
                await conn.execute("SET TRANSACTION READ ONLY")
                await conn.execute(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
                kinds = await (await conn.execute(RATE_KINDS_SQL, {"lo": lo, "hi": hi})).fetchall()
                uses = await (await conn.execute(RATE_USES_SQL, {"lo": lo, "hi": hi})).fetchall()
                made = await (await conn.execute(RATE_CITES_MADE_SQL, {"lo": lo, "hi": hi})).fetchall()
        return ({r["source_kind"]: int(r["n"]) for r in kinds},
                [(r["event_id"], r["source_kind"], r["citing_organ"]) for r in uses],
                {r["citing_organ"]: int(r["n"]) for r in made})
