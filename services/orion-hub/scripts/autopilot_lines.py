"""What Orion said on autopilot beside a chat turn, one row per line, and what became of it (table chat_autopilot_line).

Design: docs/superpowers/specs/2026-12-30-quick-ack-repair-design.md. A promise in a quick ack is not free: the reply has to
settle it, and when no reply did, the next turn in that thread is told of it.

The row is written when the line is said, so a turn that dies still leaves it. Hub is the only writer. Everything runs on one
thread of its own, in order: a turn's end never overtakes its own line, and neither the turn nor the event loop waits for the
database. Every failure is a log line, never a failed turn.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from orion.schemas.harness_finalize import HARNESS_EARLIER_LINES_MAX, HarnessEarlierLineV1

logger = logging.getLogger("orion-hub.autopilot_lines")

READ_WAIT_SEC = 2.0
HER_MESSAGE_MAX_CHARS = 300

_INSERT_SQL = """
INSERT INTO chat_autopilot_line (line_id, message_id, session_id, kind, line, miss_reason, said_at)
VALUES (:line_id, :message_id, :session_id, :kind, :line, :miss_reason, :said_at) ON CONFLICT (line_id) DO NOTHING
"""
_ENDED_SQL = """
UPDATE chat_autopilot_line SET turn_end = :turn_end, ended_at = now(), end_inferred = false WHERE message_id = :message_id AND turn_end IS NULL
"""
# How many delivered replies may know of a line that none of them is known to have settled (Juniper, 2026-12-30: "one more time").
TELLINGS_MAX = 2
# told_turns: every later message whose turn was told of the line, last one last. told_answered: those whose reply came and was
# counted. told_in: the one that has the line now, and it is not over yet.
_NOT_SETTLED = "coalesce(settled, '') NOT IN ('reply', 'told_later')"
_BEING_TOLD = f"told_in IS NOT NULL AND NOT told_in = ANY(told_answered) AND {_NOT_SETTLED}"
# The turn that was told of an earlier line died too, so nobody settled it: the next one is told. That costs no telling.
_TELL_AGAIN_SQL = f"""
UPDATE chat_autopilot_line SET told_in = NULL, told_at = NULL WHERE told_in = :message_id AND {_BEING_TOLD}
"""
# A reply that is saved outranks an end that was written while it was still on its way, and "it settled its own line" outranks what
# is known of a later reply. Its own reply knew of the line; when nobody checked that reply and a later turn was already told, it
# is counted here, else when the line is told (_TELL_SQL). A line from before this Hub started may have been known to its reply, so it is never called unseen.
_ANSWERED_SQL = """
UPDATE chat_autopilot_line SET turn_end = 'answered', ended_at = CASE WHEN turn_end = 'answered' THEN ended_at ELSE now() END, end_inferred = false, answered_in = :answered_in,
  tellings = tellings + CASE WHEN turn_end IS DISTINCT FROM 'answered' AND kind = 'ack' AND line IS NOT NULL AND cardinality(told_turns) > 0
    AND message_id = ANY(CAST(:seen AS text[])) AND :settled = 'unknown' THEN 1 ELSE 0 END,
  told_late = CASE WHEN turn_end IS DISTINCT FROM 'answered' AND kind = 'ack' AND line IS NOT NULL AND cardinality(told_turns) > 0
    AND message_id = ANY(CAST(:seen AS text[])) AND :settled = 'unknown' THEN array_append(told_late, message_id) ELSE told_late END,
  session_id = coalesce(session_id, :session_id),
  settled = CASE WHEN kind = 'ack' AND line IS NOT NULL
    THEN CASE WHEN message_id = ANY(CAST(:seen AS text[])) AND :settled = 'reply' AND settled IS DISTINCT FROM 'told_later' THEN 'reply'
      WHEN message_id = ANY(CAST(:seen AS text[])) AND :settled = 'open' AND settled = 'unseen' THEN 'open'
      ELSE coalesce(nullif(settled, 'unknown'), CASE WHEN message_id = ANY(CAST(:seen AS text[])) THEN :settled
        WHEN said_at < :hub_started THEN 'unknown' ELSE 'unseen' END) END END
WHERE message_id = ANY(:message_ids) AND (turn_end IS DISTINCT FROM 'answered'
  OR (message_id = ANY(CAST(:seen AS text[])) AND (settled = 'unknown'    -- the sweep saw the saved reply before the judge's answer came
    OR (settled = 'unseen' AND :settled = 'open')    -- its first save failed, and the lane's end closed the row without the judge
    OR (settled NOT IN ('reply', 'told_later') AND :settled = 'reply'))))
"""
# The turn that was told of an earlier line answered. That alone settles nothing: the judge says it. When it is not known to be
# settled and a telling is left, told_in is empty again, so the next turn is told. A reply can be saved after its turn was given up
# and another turn was told: it counts, "settled" always wins, and anything less leaves the line with the turn that has it now.
def _told(by: str) -> str:
    keep = f"(:told = 'told_later' OR tellings + 1 >= {TELLINGS_MAX})"
    return f"""settled = CASE WHEN :told <> 'told_later' AND settled IN ('told_open', 'told_unknown') AND told_turns[cardinality(told_turns)] <> {by}
    THEN settled ELSE :told END,
  tellings = tellings + 1, told_answered = array_append(told_answered, {by}),
  told_late = CASE WHEN told_in IS DISTINCT FROM {by} THEN array_append(told_late, {by}) ELSE told_late END,
  told_in = CASE WHEN :told <> 'told_later' AND told_in <> {by} THEN told_in WHEN {keep} THEN {by} END,
  told_at = CASE WHEN told_in = {by} THEN CASE WHEN {keep} THEN told_at END WHEN :told <> 'told_later' THEN told_at END"""


_TOLD_LATER_SQL = f"""
UPDATE chat_autopilot_line SET {_told("CAST(:answered_in AS text)")}
WHERE {_NOT_SETTLED} AND :answered_in = ANY(told_turns) AND NOT :answered_in = ANY(told_answered)
"""
# The sweep saw the saved reply before the judge's answer came. That telling is counted already.
_TOLD_LATER_LATE_SQL = f"""
UPDATE chat_autopilot_line SET settled = :told, told_in = CASE WHEN :told = 'told_later' THEN :answered_in ELSE told_in END,
  told_at = CASE WHEN :told <> 'told_later' OR told_in = :answered_in THEN told_at END
WHERE {_NOT_SETTLED} AND :answered_in = ANY(told_answered) AND (:told = 'told_later' OR (settled = 'told_unknown'
  AND told_answered[cardinality(told_answered)] = :answered_in AND coalesce(told_in, :answered_in) = :answered_in))
"""
# A message that is tried again may be told of other lines than its dead attempt was. What it no longer has, its reply does not settle.
_FORGET_SQL = """
UPDATE chat_autopilot_line SET told_turns = array_remove(told_turns, :message_id)
WHERE :message_id = ANY(told_turns) AND NOT :message_id = ANY(told_answered) AND told_in IS DISTINCT FROM :message_id
"""
# A line comes back when its turn died or was put off, when the judge said that its reply left something of it standing, when
# that reply was written without knowing of it, or when no judge gave an answer. And one more time when the reply that was told
# of it is not known to have settled it. Not after a no of Orion's (declined): that is an answer.
# 'unknown': its own reply knew of the line, so that was the first telling.
_TELL_SQL = f"""
UPDATE chat_autopilot_line l SET told_in = :message_id, told_turns = array_append(array_remove(l.told_turns, :message_id), :message_id), told_at = now(),
  tellings = CASE WHEN l.settled = 'unknown' THEN greatest(l.tellings, 1) ELSE l.tellings END
WHERE l.line_id IN (
  SELECT o.line_id FROM chat_autopilot_line o
  WHERE o.session_id = :session_id AND o.kind = 'ack' AND o.line IS NOT NULL AND o.message_id <> :message_id
    AND (o.told_in IS NULL OR o.told_in = :message_id) AND NOT :message_id = ANY(o.told_answered)
    AND o.tellings < {TELLINGS_MAX}
    AND (o.settled IN ('open', 'unseen', 'unknown', 'told_open', 'told_unknown') OR (o.settled IS NULL AND o.turn_end IN ('stopped', 'failed', 'dropped', 'deferred')))
  ORDER BY o.said_at LIMIT :most FOR UPDATE)
RETURNING l.line, l.said_at, l.turn_end, l.end_inferred, l.settled,
  left(coalesce((SELECT p.message FROM chat_turn_path p WHERE p.chat_correlation_id = l.message_id),
                (SELECT c.prompt FROM chat_history_log c WHERE c.correlation_id = coalesce(l.answered_in, l.message_id) LIMIT 1)),
       :her_max) AS her_message
"""
# Lines whose end was never written: Hub died, or the end was lost. A durable message that still runs is left alone. After a new
# start one minute is enough: a live turn died with the old Hub, and only a reply that was on its way can still be saved.
# When another table says how the turn ended, its time counts. When nothing does, "failed" is a conclusion: end_inferred says so,
# and ended_at is then the time of that conclusion.
_SWEEP_SQL = """
UPDATE chat_autopilot_line a SET turn_end = e.how, ended_at = coalesce(e.at, now()), end_inferred = e.how = 'failed' AND e.at IS NULL,
  answered_in = CASE WHEN e.how = 'answered' THEN a.message_id END,
  settled = CASE WHEN e.how = 'answered' AND a.kind = 'ack' AND a.line IS NOT NULL THEN coalesce(a.settled, 'unknown') ELSE a.settled END
FROM (
  SELECT l.line_id, CASE WHEN r.at IS NOT NULL THEN r.at WHEN p.closed_reason IN ('stopped', 'declined') THEN p.closed_at ELSE p.unanswered_at END AS at, CASE
    WHEN r.at IS NOT NULL THEN 'answered'
    WHEN p.closed_reason IN ('stopped', 'declined') THEN p.closed_reason
    WHEN p.unanswered_at IS NOT NULL THEN 'failed'
    WHEN (p.chat_correlation_id IS NULL OR p.path = 'live') AND l.said_at < :hub_started THEN 'failed'
    WHEN l.said_at < now() - interval '1 day' THEN 'failed' END AS how
  FROM chat_autopilot_line l LEFT JOIN chat_turn_path p ON p.chat_correlation_id = l.message_id
    LEFT JOIN LATERAL (SELECT greatest(min(c.created_at) AT TIME ZONE 'UTC', l.said_at) AS at FROM chat_history_log c
      WHERE c.correlation_id = l.message_id AND btrim(coalesce(c.response, '')) <> '' HAVING count(*) > 0) r ON true
  WHERE l.turn_end IS NULL AND (l.said_at < now() - interval '10 minutes'
    OR (l.said_at < :hub_started AND now() > CAST(:hub_started AS timestamptz) + interval '1 minute'))) e
WHERE a.line_id = e.line_id AND e.how IS NOT NULL
"""
# The same for the turn that was told of an earlier line. It may have no line of its own, so its own rows alone do not say it.
_SWEEP_TOLD_LATER_SQL = f"""
UPDATE chat_autopilot_line t SET {_told("t.told_in")}
WHERE {_BEING_TOLD}
  AND EXISTS (SELECT 1 FROM chat_history_log c WHERE c.correlation_id = t.told_in AND btrim(coalesce(c.response, '')) <> '')
"""
_SWEEP_TOLD_SQL = f"""
UPDATE chat_autopilot_line t SET told_in = NULL, told_at = NULL
WHERE {_BEING_TOLD} AND (
  EXISTS (SELECT 1 FROM chat_autopilot_line d WHERE d.message_id = t.told_in AND d.turn_end <> 'answered')
  OR EXISTS (SELECT 1 FROM chat_turn_path p WHERE p.chat_correlation_id = t.told_in
             AND (p.closed_reason IN ('stopped', 'declined') OR p.unanswered_at IS NOT NULL))
  OR (t.told_at < :hub_started AND now() > CAST(:hub_started AS timestamptz) + interval '1 minute'
      AND NOT EXISTS (SELECT 1 FROM chat_turn_path p WHERE p.chat_correlation_id = t.told_in AND p.path <> 'live'))
  OR t.told_at < now() - interval '1 day')
"""


class AutopilotLines:
    def __init__(self, *, engine_getter: Optional[Callable[[], Any]] = None) -> None:
        self._engine_getter = engine_getter
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autopilot-lines")
        self._started = datetime.now(timezone.utc)

    def _engine(self) -> Any:
        if self._engine_getter is not None:
            return self._engine_getter()
        from scripts.pg_engine import get_engine

        return get_engine()

    def _run(self, *statements: tuple[str, Mapping[str, Any]]) -> Optional[list[dict[str, Any]]]:
        """All in one transaction. Returns the rows of the last one that returns any, or None when nothing could be done."""
        try:
            import sqlalchemy

            engine = self._engine()
            if engine is None:
                return None
            rows: list[dict[str, Any]] = []
            with engine.begin() as conn:
                conn.exec_driver_sql("SET LOCAL statement_timeout = '10s'")
                for sql, params in statements:
                    result = conn.execute(sqlalchemy.text(sql), dict(params))
                    if result.returns_rows:
                        rows = [dict(r) for r in result.mappings()]
            return rows
        except Exception as exc:  # noqa: BLE001 -- a missing row must not cost her the turn
            logger.warning("autopilot_lines_failed what=%s err=%s", " ".join(statements[0][0].split())[:60], exc)
            return None

    def _insert(self, *, line_id: str, message_id: str, session_id: Any, kind: str, line: Optional[str], miss_reason: Optional[str]) -> None:
        self._thread.submit(self._run, (_INSERT_SQL, {
            "line_id": line_id, "message_id": message_id, "session_id": str(session_id) if session_id else None, "kind": kind,
            "line": line, "miss_reason": miss_reason, "said_at": datetime.now(timezone.utc)}))

    def ack(self, message_id: str, *, session_id: Any, line: Optional[str], miss_reason: Optional[str]) -> None:
        self._insert(line_id=f"ack:{message_id}", message_id=message_id, session_id=session_id, kind="ack", line=line,
                     miss_reason=None if line else miss_reason or "failed")

    def mutter(self, message_id: str, *, session_id: Any, line: str) -> None:
        self._insert(line_id=f"mutter:{message_id}:{uuid.uuid4()}", message_id=message_id, session_id=session_id, kind="mutter",
                     line=line, miss_reason=None)

    def ended(self, message_id: str, turn_end: str) -> None:
        """Its turn is over and no reply came."""
        self._thread.submit(self._run, (_ENDED_SQL, {"message_id": message_id, "turn_end": turn_end}),
                            (_TELL_AGAIN_SQL, {"message_id": message_id}))

    def give_back(self, message_id: str) -> None:
        """This message's turn was told of earlier lines and gave no reply: the next turn is told."""
        self._thread.submit(self._run, (_TELL_AGAIN_SQL, {"message_id": message_id}))

    def answered(self, message_ids: Sequence[str], *, answered_in: str, session_id: Any, seen: Sequence[str] = (),
                 settled: Optional[bool] = None, told: Optional[int] = None, told_settled: Optional[bool] = None) -> None:
        """A reply came. ``seen``: the messages whose quick ack its turn knew of. ``settled``: what the judge said about those, None
        when no judge gave an answer. A line that is already closed as answered stays as it is. ``told``: how many earlier lines the
        governor put in front of the motor, and ``told_settled`` what the judge said of them. With 0 nobody was told, so they go back."""
        verdict = {"answered_in": answered_in, "told": "told_unknown" if told_settled is None else "told_later" if told_settled else "told_open"}
        later = () if told is None else ((_TOLD_LATER_LATE_SQL, verdict), (_TOLD_LATER_SQL, verdict)) if told else ((_TELL_AGAIN_SQL, {"message_id": answered_in}),)
        self._thread.submit(self._run, (_ANSWERED_SQL, {
            "message_ids": list(message_ids), "answered_in": answered_in, "session_id": str(session_id) if session_id else None,
            "seen": list(seen), "hub_started": self._started, "settled": "unknown" if settled is None else "reply" if settled else "open"}), *later)

    async def to_settle(self, *, session_id: Any, message_id: str) -> list[HarnessEarlierLineV1]:
        """The earlier lines in this thread that no reply settled. From here on they belong to this message's turn."""
        if not session_id:
            return []
        asked = self._thread.submit(self._run, *self._sweeps(), (_FORGET_SQL, {"message_id": message_id}), (_TELL_SQL, {
            "session_id": str(session_id), "message_id": message_id, "most": HARNESS_EARLIER_LINES_MAX,
            "her_max": HER_MESSAGE_MAX_CHARS}))
        try:
            rows = await asyncio.wait_for(asyncio.wrap_future(asked), timeout=READ_WAIT_SEC)
            lines = []
            for row in sorted(rows or [], key=lambda r: r["said_at"]):
                try:
                    lines.append(HarnessEarlierLineV1.model_validate(row))
                except ValueError as exc:    # one bad row costs that row, not the others
                    logger.warning("autopilot_line_not_told message=%s turn_end=%s err=%s", message_id, row.get("turn_end"), type(exc).__name__)
            return lines
        except Exception as exc:  # noqa: BLE001 -- the next turn is told
            logger.warning("autopilot_lines_not_read message=%s err=%s", message_id, type(exc).__name__)
            self._thread.submit(self._run, (_TELL_AGAIN_SQL, {"message_id": message_id}))
            return []

    def _sweeps(self) -> tuple[tuple[str, Mapping[str, Any]], ...]:
        started = {"hub_started": self._started}
        return (_SWEEP_SQL, started), (_SWEEP_TOLD_LATER_SQL, {"told": "told_unknown"}), (_SWEEP_TOLD_SQL, started)

    async def sweep(self) -> None:
        """Close the lines whose turn is over and that nobody closed."""
        await asyncio.wrap_future(self._thread.submit(self._run, *self._sweeps()))


autopilot_lines = AutopilotLines()
