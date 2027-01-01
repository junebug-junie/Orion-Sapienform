"""One row per `self.now` sitting: what Orion was shown, what they wrote and chose, and how it ended.

Spec: docs/superpowers/specs/2026-12-17-orion-evolving-self-design.md, Rev 11. Every step of a sitting is saved here
before the next one starts, so a run that is stopped picks up at the first step that is not saved. Each save only fills an
empty column: when two attempts of one run overlap, the first writer's words stand and the other reads them back.

``story_refs`` is set on every sitting of the new kind and on no older row. That is how the two kinds are told apart.

A waiting draft has ``finished_at`` and ``draft_state = 'waiting'`` and no ``outcome``. The outcome column has a CHECK from
the first migration that the post-pull auto-apply may not change, so "draft" is a column of its own.

Tables: services/orion-sql-db/manual_migration_self_now_sitting_v1.sql and manual_migration_self_now_story_v1.sql.
Runner: services/orion-hub/scripts/self_now_sitting_run.py. Reader: scripts/check_self_now_gate.py.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any, Mapping, Sequence

from orion.curiosity.self_now import SelfNowStory
from orion.self_state.withdrawn import NOT_WITHDRAWN

STORED = "stored"
REAFFIRMED = "reaffirmed"
REFUSED = "refused"

WAITING = "waiting"          # held for the second reading
ACCEPTED = "accepted"        # Orion said yes at the second reading
DECLINED = "declined"        # Orion said no at the second reading
REPLACED = "replaced"        # a newer draft took its place
UNSUPPORTED = "unsupported"  # rests on no record that was shown
NOT_CHOSEN = "not_chosen"    # Orion chose the earlier answer, or neither

#: The first new answer is read again by Orion at least this long after it was written.
REREAD_AFTER = timedelta(hours=6)
#: A second reading that could not run is tried again this much later.
REREAD_RETRY = timedelta(minutes=30)
#: A second reading that was sent and has said nothing for this long is tried again.
REREAD_LOST_AFTER = timedelta(hours=5)
#: After this a new sitting may be held although a draft still waits.
DRAFT_REPLACEABLE_AFTER = timedelta(days=7)

INSERT_SITTING_START_SQL = """
INSERT INTO self_now_sitting (run_id, started_at, unreadable, charter_titles, charter_sha256, story_text, story_refs)
VALUES ($1, $2, $3::jsonb, $4::jsonb, $5, $6, $7::jsonb)
ON CONFLICT (run_id) DO NOTHING
"""

SITTING_COLUMNS = (
    "run_id, started_at, unreadable, finished_at, outcome, outcome_reason, entry_id, story_text, story_refs, written_text, "
    "changed_text, answer_text, prior_entry_id, choice, rests_on, disagreements, decision, draft_state, reread_due_at, reread_run_id, "
    "reread_sent_at, reread_tries, reread_last_reason, reread_answer, reread_at"
)
READ_SITTING_SQL = f"SELECT {SITTING_COLUMNS} FROM self_now_sitting WHERE run_id = $1 AND story_refs IS NOT NULL"

# One statement per step. Each fills an empty column of a sitting that has not ended.
_OPEN = "WHERE run_id = $1 AND finished_at IS NULL"
SAVE_WRITTEN_SQL = f"UPDATE self_now_sitting SET written_text = $2 {_OPEN} AND written_text IS NULL"
SAVE_ANSWER_SQL = f"UPDATE self_now_sitting SET answer_text = $2 {_OPEN} AND answer_text IS NULL"
SAVE_CHOICE_SQL = f"UPDATE self_now_sitting SET choice = $2, prior_entry_id = $3 {_OPEN} AND choice IS NULL"
SAVE_MARKS_SQL = f"UPDATE self_now_sitting SET rests_on = $2::jsonb, disagreements = coalesce(disagreements, $3::jsonb) {_OPEN} AND rests_on IS NULL"
# Orion's own changed words stand beside the first ones. The marks were made for those, so they are made again; what was
# found stays on record.
SAVE_KEEP_SQL = f"UPDATE self_now_sitting SET decision = 'keep' {_OPEN} AND decision IS NULL"
SAVE_CHANGE_SQL = (
    f"UPDATE self_now_sitting SET decision = 'change', changed_text = $2, answer_text = NULL, rests_on = NULL {_OPEN} AND decision IS NULL"
)

# What Orion replied at each step after the first, whole and in order, with any reply that was unclear. The columns hold
# what code read from it; this holds why, in Orion's words. It is only ever added to.
SAVE_REPLY_SQL = """
UPDATE self_now_sitting SET replies = coalesce(replies, '[]'::jsonb)
  || jsonb_build_array(jsonb_build_object('step', $2::text, 'at', $3::timestamptz, 'said', $4::text))
WHERE run_id = $1
"""
# Which question the marks answered: the sharper one (FELT_IN_STORY) is kept under a step name of its own, because the switch can turn between
# the marks and the second reading. The last one counts: a changed answer is marked again.
MARK, MARK_MISSING = "mark", "mark_missing"
ASKED_MISSING_SQL = f"""
SELECT r ->> 'step' = '{MARK_MISSING}' AS missing FROM self_now_sitting s, jsonb_array_elements(s.replies) WITH ORDINALITY t(r, i)
WHERE s.run_id = $1 AND r ->> 'step' IN ('{MARK}', '{MARK_MISSING}') ORDER BY i DESC LIMIT 1
"""
# For the end of a run that did not end the sitting itself. An older row with no story is closed too.
FINISH_SITTING_SQL = f"""
UPDATE self_now_sitting SET finished_at = $2, outcome = $3, outcome_reason = $4, entry_id = $5, draft_state = $6 {_OPEN}
"""
# A run can end after its answer reached the table and before its sitting was closed.
LANDED_SQL = "SELECT entry_id FROM self_concept_history WHERE entry_id = 'self-definition:' || $1"
# A second reading is only due for a draft that waits. Any older waiting draft is replaced in the same statement.
HOLD_DRAFT_SQL = f"""
WITH held AS (
  UPDATE self_now_sitting SET finished_at = $2, draft_state = '{WAITING}', reread_due_at = $3, reread_tries = 0 {_OPEN}
  RETURNING run_id
)
UPDATE self_now_sitting SET draft_state = '{REPLACED}', outcome = '{REFUSED}', outcome_reason = 'replaced_by:' || $1, reread_due_at = NULL
WHERE draft_state = '{WAITING}' AND run_id <> $1 AND EXISTS (SELECT 1 FROM held)
"""

WAITING_DRAFT_SQL = f"""
SELECT {SITTING_COLUMNS} FROM self_now_sitting WHERE draft_state = '{WAITING}' ORDER BY finished_at DESC LIMIT 1
"""
# The row itself is the clock: it is due when its time has passed, whatever Hub remembers.
CLAIM_REREAD_SQL = f"""
UPDATE self_now_sitting SET reread_run_id = $2, reread_sent_at = $3, reread_due_at = $4, reread_tries = coalesce(reread_tries, 0) + 1
WHERE run_id = $1 AND draft_state = '{WAITING}' AND reread_due_at <= $3
"""
# Also after Orion has answered: a yes that could not be stored is stored by the next try, without asking again.
REARM_REREAD_SQL = f"""
UPDATE self_now_sitting SET reread_due_at = $2, reread_last_reason = $3 WHERE run_id = $1 AND draft_state = '{WAITING}'
"""
REREAD_RUN_ENDED_SQL = f"""
UPDATE self_now_sitting SET reread_due_at = $2, reread_last_reason = $3 WHERE reread_run_id = $1 AND draft_state = '{WAITING}'
"""
READ_REREAD_SQL = f"SELECT {SITTING_COLUMNS} FROM self_now_sitting WHERE reread_run_id = $1"
SAVE_REREAD_ANSWER_SQL = f"""
UPDATE self_now_sitting SET reread_answer = $2, reread_at = $3 WHERE run_id = $1 AND draft_state = '{WAITING}' AND reread_answer IS NULL
"""
ACCEPT_DRAFT_SQL = f"""
UPDATE self_now_sitting SET draft_state = '{ACCEPTED}', outcome = '{STORED}', entry_id = $2, reread_due_at = NULL
WHERE run_id = $1 AND draft_state = '{WAITING}' AND reread_answer = 'yes'
"""
DECLINE_DRAFT_SQL = f"""
UPDATE self_now_sitting SET draft_state = '{DECLINED}', outcome = '{REFUSED}', outcome_reason = 'orion_said_no_at_the_second_reading',
  reread_due_at = NULL
WHERE run_id = $1 AND draft_state = '{WAITING}' AND reread_answer = 'no'
"""

# The answer the next sitting is set beside: the newest one from a sitting of this kind that Orion has not taken back.
EARLIER_ANSWER_SQL = f"""
SELECT h.entry_id, h.version, h.created_at, h.content FROM self_concept_history h
JOIN self_now_sitting s ON h.entry_id = 'self-definition:' || s.run_id
WHERE h.concept_id = 'self:definition' AND h.{NOT_WITHDRAWN} AND s.story_refs IS NOT NULL
ORDER BY h.created_at DESC LIMIT 1
"""
# When the last answer of this kind was given: a new one, or an earlier one kept. A draft is not an answer yet.
LAST_ANSWERED_SQL = f"""
SELECT max(s.started_at) AS ts FROM self_now_sitting s JOIN self_concept_history h ON h.entry_id = s.entry_id
WHERE s.story_refs IS NOT NULL AND s.outcome IN ('{STORED}', '{REAFFIRMED}') AND h.{NOT_WITHDRAWN}
"""


def start_args(*, run_id: str, started_at: datetime, story: SelfNowStory) -> tuple[Any, ...]:
    """Arguments of ``INSERT_SITTING_START_SQL``. ``unreadable`` must be a map: a missing one is an error, never "every
    source was read". An unread charter stores NULL titles, not an empty list."""
    if not isinstance(story.unreadable, Mapping):
        raise TypeError("unreadable must be a map of source -> reason")
    return (
        run_id, started_at, json.dumps(dict(story.unreadable), sort_keys=True),
        json.dumps(list(story.charter_titles)) if story.charter_sha256 else None, story.charter_sha256 or None,
        story.text, json.dumps(story.refs_json(), ensure_ascii=False),
    )


def jsonb(value: Any) -> Any:
    """asyncpg hands jsonb back as text."""
    return json.loads(value) if isinstance(value, str) else value


def dumps(value: Sequence[Any]) -> str:
    return json.dumps(list(value), ensure_ascii=False)
