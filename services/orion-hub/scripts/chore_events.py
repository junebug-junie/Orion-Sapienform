"""Write one chore row into temporal_self_event.

Hub inserts the row. The chronicle reads it back by source_kind ``chore`` and
source_table ``hub``. The same event id is inserted again as a no-op. No
Postgres URL logs and returns False; the caller decides whether the board can
still move.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from orion.chores.experience import SUBJECT_REF, event_id, payload, source_ref

logger = logging.getLogger("orion-hub.chore_events")

INSERT_SQL = """
INSERT INTO temporal_self_event (
    event_id, day_id, occurred_at, source_kind, source_table, source_ref,
    subject_ref, label, verdict, payload_json
) VALUES (
    :event_id, :day_id, :occurred_at, 'chore', 'hub', :source_ref,
    :subject_ref, :label, :verdict, CAST(:payload AS jsonb)
) ON CONFLICT (event_id) DO NOTHING
"""


def _utc_iso(when: datetime) -> str:
    aware = when.astimezone(timezone.utc) if when.tzinfo else when.replace(tzinfo=timezone.utc)
    return aware.isoformat().replace("+00:00", "Z")


def write_chore_event(*, issue: int, verdict: str, day: str, occurred_at: datetime,
                      act_id: Optional[str] = None, pr_url: Optional[str] = None,
                      label: Optional[str] = None,
                      merged_at: Optional[str] = None,
                      noticed_at: Optional[datetime] = None,
                      concern_id: Optional[str] = None, seated: Optional[bool] = None,
                      writer: Optional[Callable[[dict[str, Any]], bool]] = None) -> bool:
    body = {
        "event_id": event_id(day, issue, verdict),
        "day_id": day,
        "occurred_at": occurred_at.astimezone(timezone.utc) if occurred_at.tzinfo else occurred_at.replace(tzinfo=timezone.utc),
        "source_ref": source_ref(day, issue, verdict),
        "subject_ref": SUBJECT_REF,
        "label": label or f"{verdict} issue #{int(issue)}",
        "verdict": verdict,
        "payload": payload(
            issue=issue, verdict=verdict, day=day, act_id=act_id, pr_url=pr_url,
            merged_at=merged_at,
            noticed_at=_utc_iso(noticed_at) if noticed_at is not None else None,
            concern_id=concern_id, seated=seated),
    }
    if writer is not None:
        try:
            return bool(writer(body))
        except Exception as exc:  # noqa: BLE001
            logger.warning("chore_event_unwritten issue=%s verdict=%s err=%s", issue, verdict, type(exc).__name__)
            return False
    uri = os.getenv("POSTGRES_URI", "").strip()
    if not uri:
        logger.warning("chore_event_unwritten issue=%s verdict=%s reason=no_postgres", issue, verdict)
        return False
    try:
        from sqlalchemy import text

        from scripts.pg_engine import module_engine

        engine = module_engine(__name__ + ".chore", uri)
        with engine.begin() as conn:
            conn.execute(text(INSERT_SQL), {
                "event_id": body["event_id"],
                "day_id": body["day_id"],
                "occurred_at": body["occurred_at"],
                "source_ref": body["source_ref"],
                "subject_ref": body["subject_ref"],
                "label": body["label"],
                "verdict": body["verdict"],
                "payload": json.dumps(body["payload"]),
            })
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("chore_event_unwritten issue=%s verdict=%s err=%s", issue, verdict, type(exc).__name__)
        return False
