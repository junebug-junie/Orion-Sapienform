"""Write one chore row, one letter-fix row, or one camera on/off row into temporal_self_event.

Hub inserts the row. The chronicle reads it back by source_kind (``chore``,
``letter_chore`` or ``camera_switch``) and source_table ``hub``. The same event id is inserted again as a no-op. No
Postgres URL logs and returns False; the caller decides whether the board can
still move.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional

from orion.chores.experience import SUBJECT_REF, event_id, payload, source_ref
from orion.chores.turn import denver_day

logger = logging.getLogger("orion-hub.chore_events")

REASON_WITHHELD = "withheld: the private-name check could not run"

INSERT_SQL = """
INSERT INTO temporal_self_event (
    event_id, day_id, occurred_at, source_kind, source_table, source_ref,
    subject_ref, label, verdict, payload_json
) VALUES (
    :event_id, :day_id, :occurred_at, :source_kind, 'hub', :source_ref,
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
        "subject_ref": f"chore:{int(issue)}",
        "label": label or f"{verdict} issue #{int(issue)}",
        "verdict": verdict,
        "payload": payload(
            issue=issue, verdict=verdict, day=day, act_id=act_id, pr_url=pr_url,
            merged_at=merged_at,
            noticed_at=_utc_iso(noticed_at) if noticed_at is not None else None,
            concern_id=concern_id, seated=seated),
    }
    return _store(body, "chore", what=f"issue={issue}", writer=writer)


def clean_reason(text: Any, *, hashes_loader: Optional[Callable[[], set[str]]] = None) -> str:
    """A reason with every private name taken out. When the name list cannot be read, the reason is withheld."""
    from orion.privacy.personal_terms import redact_terms

    if hashes_loader is None:
        from scripts.consult_tickets import load_personal_hashes as hashes_loader
    flat = " ".join(str(text or "").split())
    if not flat:
        return ""
    try:
        return redact_terms(flat, hashes_loader())
    except Exception as exc:  # noqa: BLE001 -- fail closed
        logger.warning("letter_chore_reason_withheld err=%s", type(exc).__name__)
        return REASON_WITHHELD


def write_letter_chore_event(*, day: str, verdict: str, occurred_at: datetime, facts: Mapping[str, Any],
                             writer: Optional[Callable[[dict[str, Any]], bool]] = None,
                             hashes_loader: Optional[Callable[[], set[str]]] = None) -> bool:
    """One moment of a fix picked from a daily letter. A reason and an evidence line are checked for
    private names here, always."""
    from orion.chores import letter_chore as lc

    facts = {**facts, **{k: clean_reason(facts[k], hashes_loader=hashes_loader) for k in ("reason", "evidence") if facts.get(k)}}
    at = occurred_at.astimezone(timezone.utc) if occurred_at.tzinfo else occurred_at.replace(tzinfo=timezone.utc)
    event_id_ = lc.event_id(day, verdict, facts.get("attempt"))
    ref = event_id_[len(lc.EVENT_PREFIX):]
    return _store({
        "event_id": event_id_, "day_id": denver_day(at), "occurred_at": at, "source_ref": ref,
        "subject_ref": f"letter_chore:{day}", "label": lc.label(verdict, day), "verdict": verdict,
        "payload": lc.payload(day=day, verdict=verdict, facts=facts),
    }, "letter_chore", what=f"letter={day}", writer=writer)


def write_camera_switch_event(*, stream_id: str, state: str, occurred_at: datetime,
                              writer: Optional[Callable[[dict[str, Any]], bool]] = None) -> bool:
    """The note to Orion that Juniper turned a camera off or on (scripts/camera_switch_routes.py)."""
    from orion.vision import camera_switch as cs

    return _store({
        "event_id": cs.event_id(stream_id, state, occurred_at), "day_id": denver_day(occurred_at),
        "occurred_at": occurred_at, "source_ref": cs.source_ref(stream_id, state, occurred_at),
        "subject_ref": cs.subject_ref(stream_id), "label": cs.label(stream_id, state), "verdict": state,
        "payload": {"stream_id": stream_id, "state": state},
    }, cs.KIND, what=f"camera={stream_id}", writer=writer)


def _store(body: dict[str, Any], kind: str, *, what: str,
           writer: Optional[Callable[[dict[str, Any]], bool]]) -> bool:
    verdict = body["verdict"]
    if writer is not None:
        try:
            return bool(writer(body))
        except Exception as exc:  # noqa: BLE001
            logger.warning(kind + "_event_unwritten %s verdict=%s err=%s", what, verdict, type(exc).__name__)
            return False
    uri = os.getenv("POSTGRES_URI", "").strip()
    if not uri:
        logger.warning(kind + "_event_unwritten %s verdict=%s reason=no_postgres", what, verdict)
        return False
    try:
        from sqlalchemy import text

        from scripts.pg_engine import module_engine

        engine = module_engine(__name__ + ".chore", uri)
        with engine.begin() as conn:
            conn.execute(text(INSERT_SQL), {
                "event_id": body["event_id"],
                "source_kind": kind,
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
        logger.warning(kind + "_event_unwritten %s verdict=%s err=%s", what, verdict, type(exc).__name__)
        return False
