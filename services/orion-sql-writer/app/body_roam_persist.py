"""Body car free roam: store roam segments and planner decisions. Open and close Orion's roam acts.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md.

Two routes, both idempotent (insert, on conflict do nothing):
- physical_body.roam_segment.v1 -> embodied_roam_segment. After the commit, and also on a replay, sql-writer acks
  the Pi on orion:physical_body:stored with the event id pbr-<segment_id>. The Pi puts its outbox id in the
  envelope trace (trace["outbox_event_id"]); it is used when it names this segment, else the base id is.
  The Pi stops republishing a segment only when that ack arrives.
- body_roam.decision.v1 -> body_roam_decision. The planner is on Athena and keeps no outbox, so there is no ack.

A segment that does not validate is dead-lettered (bus_fallback_log) and acked as rejected {event_id: reason}
when an id can be read, so the Pi stops retrying and the reject stays visible. A database error is dead-lettered
and NOT acked: the Pi republishes it later. A decision that does not validate is dead-lettered.
What a look was of (NEVER_DEAD_LETTERED) never reaches a dead letter or a log: Orion can forget a place, and nothing would
clear those copies. So a failed decision is logged by its cause alone, never with the row (loggable_error).

Acts (orion/grammar/body_roam_acts.py). In the SAME transaction that stores a segment:
- a segment of a roam Orion started opens the roam act if it has no row yet;
- the last segment of that roam (roam_ended_reason set) closes it, graded from every stored segment of the roam;
- a last segment that says stopped_by_orion opens and closes the stop act, whoever started the roam.
A replay opens and closes nothing new (first close wins). A roam Juniper started opens no roam act.
The act ledger switch SQL_WRITER_ACT_LEDGER_ENABLED turns all of it off.

Message fields that are deliberately not columns: kind, schema_version, body_id (one car).
"""
from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from pydantic import ValidationError

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.grammar import body_roam_acts as roam_acts
from orion.schemas.physical_body import PhysicalBodyStoredV1
from orion.schemas.physical_body_roam import (
    BODY_ROAM_DECISION_KIND,
    PHYSICAL_BODY_ROAM_SEGMENT_KIND,
    BodyRoamDecisionV1,
    PhysicalBodyRoamSegmentV1,
)

logger = logging.getLogger("sql-writer.body_roam")

SEGMENT_EVENT_PREFIX = "pbr-"
SEGMENT_TABLE = "embodied_roam_segment"
DECISION_TABLE = "body_roam_decision"
ACT_COMPONENT = "sql-writer.body_roam_persist"
# The Pi runtime made the segment that carries the act. It is a registered act producer (orion/grammar/acts.py).
ACT_SOURCE_SERVICE = "orion-body-runtime"
MESSAGE_ONLY_FIELDS = frozenset({"kind", "schema_version", "body_id"})

_SEGMENT_COLUMNS = (
    "segment_id", "roam_id", "lease_id", "seq_no", "started_by", "intent", "why", "correlation_id", "started_at",
    "ended_at", "uno_session", "speed_ceiling", "trace", "events", "driven_share", "shift_px_total", "stuck_count",
    "escapes", "decision_ids", "look_before", "look_after", "roam_ended_reason", "sense_trace",
)
_DECISION_COLUMNS = (
    "decision_id", "roam_id", "correlation_id", "decided_at", "intent", "look_sha256", "look_taken_at", "caption",
    "place_id", "place_is_new", "options", "chosen_by", "chosen", "probabilities", "kev_latency_ms", "bias", "pace",
    "outcome", "timings_ms", "look_embedding", "embedding_model", "belief", "place_sure", "route_guess",
    "place_refused", "map_state",
)
# What a look was of, and where. Taken out of a decision before it is dead-lettered, wherever it stands in the message.
NEVER_DEAD_LETTERED = frozenset({"look_embedding", "look_sha256", "caption", "place_id", "place_is_new", "belief", "route_guess",
                                 "things", "summary", "novelty", "holds_target"})


def segment_event_id(segment_id: Any) -> Optional[str]:
    """The Pi outbox id of a segment."""
    if not isinstance(segment_id, str) or not segment_id.strip():
        return None
    return f"{SEGMENT_EVENT_PREFIX}{segment_id}"


def segment_ack_id(seg: PhysicalBodyRoamSegmentV1, traced: Optional[str]) -> str:
    """The id to ack: the traced outbox id when it names this segment, else the base id."""
    base = segment_event_id(seg.segment_id) or ""
    if traced and (traced == base or traced.startswith(base + "-")):
        return traced
    return base


def segment_row(seg: PhysicalBodyRoamSegmentV1, *, node: Optional[str], received_at: datetime,
                now: datetime) -> dict[str, Any]:
    data = seg.model_dump(mode="python")
    row = {c: data[c] for c in _SEGMENT_COLUMNS}
    row.update(node=node, received_at=received_at, stored_at=now)
    return row


def decision_row(dec: BodyRoamDecisionV1, *, now: datetime) -> dict[str, Any]:
    data = dec.model_dump(mode="json")
    row = {c: data[c] for c in _DECISION_COLUMNS}
    # Times stay datetimes for the driver; the JSON columns are already plain.
    row["decided_at"] = dec.decided_at
    row["look_taken_at"] = dec.look_taken_at
    row["stored_at"] = now
    return row


# ------------------------------------------------------------------ acts (in the caller's transaction)
def _act_exists(sess: Any, act_id: str) -> bool:
    from sqlalchemy import text

    return sess.execute(text("SELECT 1 FROM grammar_acts WHERE act_id = :a"), {"a": act_id}).first() is not None


def _open(sess: Any, act: Any, *, correlation_id: Optional[str], at: datetime) -> bool:
    from orion.grammar.act_ledger import open_act
    from orion.grammar.acts import act_opened_event

    if _act_exists(sess, act.act_id):
        return False
    open_act(sess, act_opened_event(act, source_service=ACT_SOURCE_SERVICE, source_component=ACT_COMPONENT,
                                    correlation_id=correlation_id, at=at))
    return True


def _close(sess: Any, act: Any, outcome: Any) -> bool:
    from orion.grammar.act_ledger import close_act

    return bool(close_act(sess, None, act=act, outcome=outcome, close_event_id=f"roam_segment:{act.act_id}").closed)


def roam_acts_in_session(sess: Any, seg: PhysicalBodyRoamSegmentV1, *, received_at: datetime) -> dict[str, list[str]]:
    """Open and close this segment's roam acts. Returns {"opened": [...], "closed": [...]} act ids.

    Times are sql-writer's (Athena's clock), like the traverse acts: a Pi clock that runs behind, or an outbox
    replay hours later, cannot open an act that is already past its horizon.
    """
    from sqlalchemy import text

    out: dict[str, list[str]] = {"opened": [], "closed": []}
    ended = seg.roam_ended_reason
    if seg.started_by == roam_acts.ORION:
        act = roam_acts.build_roam_act(seg.roam_id)
        if _open(sess, act, correlation_id=seg.correlation_id, at=received_at):
            out["opened"].append(act.act_id)
        if ended is not None:
            rows = sess.execute(
                text("SELECT trace, events FROM embodied_roam_segment WHERE roam_id = :r ORDER BY seq_no"),
                {"r": seg.roam_id},
            ).mappings().all()
            outcome = roam_acts.roam_act_outcome([dict(r) for r in rows], ended_reason=ended, at=received_at)
            if _close(sess, act, outcome):
                out["closed"].append(act.act_id)
    if ended == roam_acts.STOPPED_BY_ORION:
        stop = roam_acts.build_roam_stop_act(seg.roam_id)
        if _open(sess, stop, correlation_id=seg.correlation_id, at=received_at):
            out["opened"].append(stop.act_id)
        if _close(sess, stop, roam_acts.roam_stop_outcome(received_at)):
            out["closed"].append(stop.act_id)
    return out


def store_segment_in_session(sess: Any, seg: PhysicalBodyRoamSegmentV1, *, node: Optional[str],
                             received_at: datetime, now: Optional[datetime] = None,
                             acts: bool = True) -> tuple[bool, dict[str, list[str]]]:
    """Insert one segment (a replay inserts nothing) and do its acts. Commits nothing."""
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from app.models.body_roam import EmbodiedRoamSegmentSQL

    row = segment_row(seg, node=node, received_at=received_at, now=now or datetime.now(timezone.utc))
    stmt = pg_insert(EmbodiedRoamSegmentSQL).values(**row).on_conflict_do_nothing(index_elements=["segment_id"])
    inserted = bool(sess.execute(stmt).rowcount)
    done = roam_acts_in_session(sess, seg, received_at=received_at) if acts else {"opened": [], "closed": []}
    return inserted, done


def _act_ledger_enabled() -> bool:
    from app.settings import settings

    return bool(getattr(settings, "sql_writer_act_ledger_enabled", True))


def db_store_segment(seg: PhysicalBodyRoamSegmentV1, *, node: Optional[str], received_at: datetime) -> bool:
    """One transaction: the segment row and its acts. True when the row is new. A database error rolls both
    back and raises: the segment is not acked and the Pi republishes it."""
    from app.db import get_session, remove_session

    sess = get_session()
    try:
        inserted, done = store_segment_in_session(sess, seg, node=node, received_at=received_at,
                                                  acts=_act_ledger_enabled())
        sess.commit()
        if done["opened"] or done["closed"]:
            logger.info("roam_acts roam_id=%s opened=%s closed=%s", seg.roam_id, done["opened"], done["closed"])
        return inserted
    except Exception:
        sess.rollback()
        raise
    finally:
        sess.close()
        remove_session()


def db_store_decision(row: dict[str, Any]) -> bool:
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from app.db import get_session, remove_session
    from app.models.body_roam import BodyRoamDecisionSQL

    sess = get_session()
    try:
        stmt = pg_insert(BodyRoamDecisionSQL).values(**row).on_conflict_do_nothing(index_elements=["decision_id"])
        result = sess.execute(stmt)
        sess.commit()
        return bool(result.rowcount)
    except Exception:
        sess.rollback()
        raise
    finally:
        sess.close()
        remove_session()


# ------------------------------------------------------------------ envelope handlers
def _first_error(exc: ValidationError) -> str:
    return str(exc.errors()[0].get("msg")) if exc.errors() else str(exc)


def dead_letter_payload(payload: Any) -> Any:
    """The decision message as a dead letter keeps it: without what the look was of, wherever a bad message put it.
    A message that is not an object is not kept at all, because nothing can be taken out of it."""
    def strip(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: strip(x) for k, x in v.items() if k not in NEVER_DEAD_LETTERED}
        return [strip(x) for x in v] if isinstance(v, (list, tuple)) else v

    if not isinstance(payload, dict):
        return {"not_kept": type(payload).__name__}
    return {**strip(payload), "look_removed": True}


def loggable_error(exc: BaseException) -> str:
    """What went wrong, without the row. SQLAlchemy adds the parameters to its message, and Postgres a DETAIL or LINE
    with the row in it. The driver's own first line has neither. A value Postgres quotes there is cut out."""
    cause = getattr(exc, "orig", None) or exc
    first = (str(cause).strip().splitlines() or [""])[0]
    first = re.split(r"\[SQL:|\[parameters:|DETAIL:", first)[0]
    first = re.sub(r"\[[-\d.,eE\s]{8,}(\]|$)", "[numbers]", first)
    name = type(exc).__name__ if cause is exc else f"{type(exc).__name__}: {type(cause).__name__}"
    return f"{name}: {first.strip()[:300]}"


async def handle_roam_segment_envelope(
    env: BaseEnvelope,
    *,
    bus: Any,
    service: ServiceRef,
    dead_letter: Callable[[str, str, Any, str], None],
    store_segment: Callable[..., bool] = db_store_segment,
    mark_written: Optional[Callable[[bool, Optional[str]], None]] = None,
    mark_failed: Optional[Callable[[Any], None]] = None,
) -> Optional[PhysicalBodyStoredV1]:
    """Store one roam segment and ack it. Returns the ack sent (None when no ack is due)."""
    from app import physical_body_persist as pbp

    payload = env.payload
    corr = str(env.correlation_id or "")
    node = getattr(env.source, "node", None) if env.source is not None else None
    received_at = datetime.now(timezone.utc)
    body_id = payload.get("body_id") if isinstance(payload, dict) else None
    body_id = body_id if isinstance(body_id, str) and body_id.strip() else "orion-body"
    traced = pbp.trace_event_id(env)

    async def _reject(reason: str) -> Optional[PhysicalBodyStoredV1]:
        logger.warning("roam_segment_rejected corr=%s reason=%s", corr, reason)
        await asyncio.to_thread(dead_letter, env.kind, corr, payload, f"roam segment rejected: {reason}")
        eid = traced or segment_event_id(payload.get("segment_id") if isinstance(payload, dict) else None)
        if not eid:
            return None
        ack = PhysicalBodyStoredV1(body_id=body_id, event_ids=[eid], rejected={eid: reason[:500]})
        await pbp._publish_ack(bus, env, ack, service=service)
        return ack

    if not isinstance(payload, dict):
        return await _reject("payload_not_object")
    try:
        seg = PhysicalBodyRoamSegmentV1.model_validate(payload)
    except ValidationError as exc:
        return await _reject(f"invalid_payload: {_first_error(exc)}")
    eid = segment_ack_id(seg, traced)
    try:
        inserted = await asyncio.to_thread(store_segment, seg, node=node, received_at=received_at)
    except Exception as exc:  # noqa: BLE001 - not acked: the Pi republishes after its backoff
        logger.exception("roam_segment_write_failed event_id=%s", eid)
        await asyncio.to_thread(dead_letter, env.kind, corr, payload, f"{SEGMENT_TABLE} write failed: {exc}")
        if mark_failed is not None:
            mark_failed(exc)
        return None
    if mark_written is not None:
        mark_written(bool(inserted), SEGMENT_TABLE)
    logger.info("roam_segment_stored event_id=%s roam_id=%s seq_no=%s new=%s ended=%s", eid, seg.roam_id,
                seg.seq_no, inserted, seg.roam_ended_reason)
    ack = PhysicalBodyStoredV1(body_id=body_id, event_ids=[eid])
    await pbp._publish_ack(bus, env, ack, service=service)
    return ack


async def handle_roam_decision_envelope(
    env: BaseEnvelope,
    *,
    dead_letter: Callable[[str, str, Any, str], None],
    store_decision: Callable[[dict[str, Any]], bool] = db_store_decision,
    mark_written: Optional[Callable[[bool, Optional[str]], None]] = None,
    mark_failed: Optional[Callable[[Any], None]] = None,
) -> Optional[bool]:
    """Store one planner decision. True: a new row. False: a replay. None: not stored (dead-lettered)."""
    payload = env.payload
    corr = str(env.correlation_id or "")
    if not isinstance(payload, dict):
        await asyncio.to_thread(dead_letter, env.kind, corr, dead_letter_payload(payload),
                                "roam decision rejected: payload_not_object")
        return None
    try:
        dec = BodyRoamDecisionV1.model_validate(payload)
    except ValidationError as exc:
        logger.warning("roam_decision_rejected corr=%s reason=%s", corr, _first_error(exc))
        await asyncio.to_thread(dead_letter, env.kind, corr, dead_letter_payload(payload),
                                f"roam decision rejected: invalid_payload: {_first_error(exc)}")
        return None
    try:
        inserted = await asyncio.to_thread(store_decision, decision_row(dec, now=datetime.now(timezone.utc)))
    except Exception as exc:  # noqa: BLE001
        # Not logger.exception: the traceback ends in the message that holds the row.
        reason = loggable_error(exc)
        logger.error("roam_decision_write_failed decision_id=%s err=%s", dec.decision_id, reason)
        await asyncio.to_thread(dead_letter, env.kind, corr, dead_letter_payload(payload),
                                f"{DECISION_TABLE} write failed: {reason}")
        if mark_failed is not None:
            mark_failed(exc)
        return None
    if mark_written is not None:
        mark_written(bool(inserted), DECISION_TABLE)
    logger.info("roam_decision_stored decision_id=%s roam_id=%s outcome=%s new=%s", dec.decision_id, dec.roam_id,
                dec.outcome, inserted)
    return bool(inserted)
