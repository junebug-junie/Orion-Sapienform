"""One row per ``self.now`` sitting: what Orion could and could not see, and how it ended (issue #5678).

The mark sits on the sitting, not on the stored version: an answer that says "nothing changed" adds no
version, and a refused draft leaves none. The start row is written before the turn is sent, so a Hub restart
cannot lose it; the end is filled in by ``run_id``. A row with no ``outcome`` is a sitting that never
finished. Orion's words are never stored here.

Table: services/orion-sql-db/manual_migration_self_now_sitting_v1.sql. Reader: scripts/check_self_now_gate.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping, Optional, Sequence

STORED = "stored"
REAFFIRMED = "reaffirmed"
REFUSED = "refused"
#: Why a stored answer counts as changed although Orion marked "still stands": the written words win.
STILL_STANDS_WITH_NEW_TEXT = "still_stands_with_new_text"

INSERT_SITTING_START_SQL = """
INSERT INTO self_now_sitting (run_id, started_at, unreadable, charter_titles, charter_sha256)
VALUES ($1, $2, $3::jsonb, $4::jsonb, $5)
ON CONFLICT (run_id) DO NOTHING
"""

# The first ending stands. The one exception: a refused sitting whose finish event is delivered again and is
# stored this time (Postgres was down the first time). Never the reverse.
FINISH_SITTING_SQL = """
UPDATE self_now_sitting
SET finished_at = $2, outcome = $3::text, outcome_reason = $4, entry_id = $5
WHERE run_id = $1
  AND (outcome IS NULL OR (outcome = 'refused' AND $3::text <> 'refused'))
"""


@dataclass(frozen=True)
class SittingEnd:
    outcome: str
    reason: Optional[str] = None
    #: The version this sitting wrote (stored) or repeated (reaffirmed).
    entry_id: Optional[str] = None


def refused(reason: str) -> SittingEnd:
    return SittingEnd(REFUSED, reason=reason)


def start_args(
    *,
    run_id: str,
    started_at: datetime,
    unreadable: Mapping[str, str],
    charter_titles: Sequence[str],
    charter_sha256: str,
) -> tuple[Any, ...]:
    """Arguments of ``INSERT_SITTING_START_SQL``. ``unreadable`` must be a map: a missing one is an
    error, never "every source was read". An unread charter stores NULL titles, not an empty list."""
    if not isinstance(unreadable, Mapping):
        raise TypeError("unreadable must be a map of source -> reason")
    return (
        run_id,
        started_at,
        json.dumps(dict(unreadable), sort_keys=True),
        json.dumps(list(charter_titles)) if charter_sha256 else None,
        charter_sha256 or None,
    )
