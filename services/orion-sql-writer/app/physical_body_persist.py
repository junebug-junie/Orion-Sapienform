"""Body car Phase 4: store body outcomes and change events, then ack the Pi.

Spec: docs/superpowers/specs/2026-12-08-body-car-phase4-experience-spec.md §4.1-4.2.

Two routes, both idempotent:
- physical_body.outcome.v1 -> embodied_action. Upsert by action_id. A timeline entry is added once
  per (status, observed_at), so an outbox replay adds nothing. status is the latest terminal status
  once one arrived, else the latest status.
- physical_body.state.v1 with change_kind -> embodied_body_event (insert, on conflict do nothing).
  A state without change_kind (a heartbeat or a publish-only change) gets no row and no ack.

After the commit, and also on conflict, sql-writer publishes PhysicalBodyStoredV1 on
orion:physical_body:stored with the outbox event id. The Pi puts that id in the envelope trace
(trace["outbox_event_id"]); for an outcome only ids of the form pbo-<action_id>-<status>[-suffix] are
taken from it, else the base pbo-<action_id>-<status> is used (older Pis). The camera witness arrives as a
second outcome, pbo-<action_id>-<status>-witness: same status and observed_at, so it adds no timeline entry
and only sets the witness fields on the row. The Pi stops republishing a row only when that
ack arrives. Postgres is the real durability; the ack only moves the Pi outbox.

A payload that does not validate, or an unknown physical_body.* kind, is dead-lettered
(bus_fallback_log) and acked as rejected {event_id: reason} when an event id can be read, so the Pi
stops retrying and the reject stays visible. A database error is dead-lettered and NOT acked: the Pi
republishes it later.
"""
from __future__ import annotations

import asyncio
import logging
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from pydantic import ValidationError

from orion.core.bus.bus_schemas import BaseEnvelope, ServiceRef
from orion.schemas.physical_body import (
    PHYSICAL_BODY_OUTCOME_KIND,
    PHYSICAL_BODY_STATE_KIND,
    PHYSICAL_BODY_STORED_KIND,
    PhysicalBodyOutcomeV1,
    PhysicalBodyStateV1,
    PhysicalBodyStoredV1,
)

logger = logging.getLogger("sql-writer.physical_body")

STORED_CHANNEL = "orion:physical_body:stored"
KIND_PREFIX = "physical_body."
HANDLED_KINDS = frozenset({PHYSICAL_BODY_OUTCOME_KIND, PHYSICAL_BODY_STATE_KIND})
TERMINAL_STATUSES = frozenset({
    "completed", "rejected", "failed", "timeout", "stopped_by_safety",
    "interrupted_manual_takeover", "unknown",
})
# The Pi's outbox event id in the envelope trace (services/orion-body-runtime/app/bus.py OUTBOX_TRACE_KEY).
OUTBOX_TRACE_KEY = "outbox_event_id"
# Old-shape outcomes (before the typed fields) carried these only as evidence_refs strings.
_EVIDENCE_KEYS = ("who", "source", "uno_session", "seq")


def is_physical_body_kind(kind: str) -> bool:
    return isinstance(kind, str) and kind.startswith(KIND_PREFIX) and kind != PHYSICAL_BODY_STORED_KIND


def outcome_event_id(action_id: Any, status: Any) -> Optional[str]:
    """The Pi outbox id of an outcome row (services/orion-body-runtime/app/runtime.py _emit_outcome)."""
    if not isinstance(action_id, str) or not action_id.strip() or not isinstance(status, str) or not status:
        return None
    return f"pbo-{action_id}-{status}"


def trace_event_id(env: Any) -> Optional[str]:
    """The outbox event id the Pi put in the envelope trace, or None."""
    trace = getattr(env, "trace", None)
    value = trace.get(OUTBOX_TRACE_KEY) if isinstance(trace, dict) else None
    return value.strip() if isinstance(value, str) and value.strip() else None


def outcome_ack_id(out: PhysicalBodyOutcomeV1, traced: Optional[str]) -> str:
    """The id to ack for one outcome: the traced outbox id when it names this action and status
    (base id or base id + "-suffix", e.g. the witness follow-up), else the base id."""
    base = outcome_event_id(out.action_id, out.status) or ""
    if traced and (traced == base or traced.startswith(base + "-")):
        return traced
    return base


def readable_event_id(kind: str, payload: Any, traced: Optional[str] = None) -> Optional[str]:
    """Best-effort outbox id from a payload that may not validate (the traced id first)."""
    if traced:
        return traced
    if not isinstance(payload, dict):
        return None
    eid = payload.get("event_id")
    if kind != PHYSICAL_BODY_OUTCOME_KIND and isinstance(eid, str) and eid.strip():
        return eid
    by_outcome = outcome_event_id(payload.get("action_id"), payload.get("status"))
    if by_outcome:
        return by_outcome
    return eid if isinstance(eid, str) and eid.strip() else None


def parse_evidence_refs(refs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ref in refs or []:
        if not isinstance(ref, str) or ":" not in ref:
            continue
        key, _, value = ref.partition(":")
        if key in _EVIDENCE_KEYS and key not in out and value:
            if key == "seq":
                try:
                    out[key] = int(value)
                except ValueError:
                    continue
            else:
                out[key] = value
    return out


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s)


def _missing(v: Any) -> bool:
    return v is None or v == "" or v == {} or v == []


def merge_action_row(
    existing: Optional[dict[str, Any]],
    out: PhysicalBodyOutcomeV1,
    *,
    node: Optional[str],
    received_at: datetime,
    now: datetime,
) -> tuple[dict[str, Any], bool]:
    """Fold one outcome into the embodied_action row. Returns (row, changed).

    Pure: the same outcome folded twice gives changed=False the second time.
    """
    row: dict[str, Any] = deepcopy(existing) if existing else {
        "action_id": out.action_id,
        "body_id": out.body_id,
        "node": node,
        "source": None, "who": None, "correlation_id": None,
        "requested": {}, "applied": {},
        "status": out.status, "reason": out.reason,
        "motion_observed": None, "witness_reason": None, "witness": {},
        "timeline": [], "uno_session": None, "seq": None, "cmd_id": None,
        "started_at": None, "ended_at": None,
        "received_at": received_at, "stored_at": now,
        "evidence_refs": [],
    }
    before = deepcopy(row)
    event_id = outcome_event_id(out.action_id, out.status)
    obs = _iso(out.observed_at)

    timeline = list(row.get("timeline") or [])
    if not any(e.get("status") == out.status and e.get("observed_at") == obs for e in timeline):
        timeline.append({"status": out.status, "reason": out.reason, "observed_at": obs, "event_id": event_id})
    timeline.sort(key=lambda e: (e.get("observed_at") or "", e.get("status") or ""))
    row["timeline"] = timeline

    terminals = [e for e in timeline if e.get("status") in TERMINAL_STATUSES]
    chosen = (terminals or timeline)[-1]
    row["status"] = chosen["status"]
    row["reason"] = chosen.get("reason")
    row["started_at"] = _parse_iso(timeline[0]["observed_at"])
    row["ended_at"] = _parse_iso(terminals[-1]["observed_at"]) if terminals else None

    legacy = parse_evidence_refs(out.evidence_refs)
    fills = {
        "node": node,
        "source": out.source or legacy.get("source"),
        "who": out.who or legacy.get("who"),
        "correlation_id": out.correlation_id,
        "uno_session": out.uno_session or legacy.get("uno_session"),
        "seq": out.seq if out.seq is not None else legacy.get("seq"),
        "cmd_id": out.command_id,
    }
    for key, value in fills.items():
        if _missing(row.get(key)) and not _missing(value):
            row[key] = value
    if _missing(row.get("requested")) and any(
        v is not None for v in (out.requested_left, out.requested_right, out.requested_ttl_ms)
    ):
        row["requested"] = {"left": out.requested_left, "right": out.requested_right, "ttl_ms": out.requested_ttl_ms}
    if out.applied_left is not None or out.applied_right is not None:
        # applied and completed carry the same Uno-acked values; applied_at (Pi wall clock when the
        # Uno telemetry showed the command running) is kept once known.
        applied: dict[str, Any] = {"left": out.applied_left, "right": out.applied_right}
        prev_at = (row.get("applied") or {}).get("applied_at")
        if out.applied_at is not None:
            applied["applied_at"] = prev_at or _iso(out.applied_at)
        elif prev_at:
            applied["applied_at"] = prev_at
        row["applied"] = applied
    # Witness: only a witness sets motion_observed; a later witness verdict replaces an earlier one.
    if out.witness_reason is not None:
        row["witness_reason"] = out.witness_reason
        row["motion_observed"] = out.motion_observed if out.witness_reason == "witnessed" else None
        row["witness"] = dict(out.witness or {})
    refs = list(row.get("evidence_refs") or [])
    for ref in out.evidence_refs:
        if ref not in refs:
            refs.append(ref)
    row["evidence_refs"] = refs

    if existing and existing.get("received_at") is not None:
        row["received_at"] = min(existing["received_at"], received_at)
    changed = existing is None or row != before
    if changed:
        row["stored_at"] = now
    return row, bool(changed)


def body_event_row(
    state: PhysicalBodyStateV1, *, node: Optional[str], received_at: datetime, now: datetime,
) -> Optional[dict[str, Any]]:
    if state.change_kind is None:
        return None
    return {
        "event_id": state.event_id,
        "body_id": state.body_id,
        "node": node or (state.provenance or {}).get("node"),
        "kind": state.change_kind,
        "from_value": state.change_from,
        "to_value": state.change_to,
        "detail": dict(state.change_detail or {}),
        "observed_at": state.observed_at,
        "received_at": received_at,
        "stored_at": now,
    }


# ------------------------------------------------------------------ database (thin, Postgres only)
_ACTION_COLUMNS = (
    "action_id", "body_id", "node", "source", "who", "correlation_id", "requested", "applied",
    "status", "reason", "motion_observed", "witness_reason", "witness", "timeline", "uno_session",
    "seq", "cmd_id", "started_at", "ended_at", "received_at", "stored_at", "evidence_refs",
)


def db_upsert_action(out: PhysicalBodyOutcomeV1, *, node: Optional[str], received_at: datetime) -> bool:
    """Row-locked read-merge-write. True when the row changed, False on a pure replay."""
    from sqlalchemy.exc import IntegrityError

    from app.db import get_session, remove_session
    from app.models.embodied_body import EmbodiedActionSQL

    for attempt in (1, 2):
        sess = get_session()
        try:
            obj = (
                sess.query(EmbodiedActionSQL)
                .filter(EmbodiedActionSQL.action_id == out.action_id)
                .with_for_update()
                .one_or_none()
            )
            existing = {c: getattr(obj, c) for c in _ACTION_COLUMNS} if obj is not None else None
            row, changed = merge_action_row(
                existing, out, node=node, received_at=received_at, now=datetime.now(timezone.utc),
            )
            if not changed:
                sess.rollback()
                return False
            if obj is None:
                sess.add(EmbodiedActionSQL(**row))
            else:
                for key, value in row.items():
                    setattr(obj, key, value)
            sess.commit()
            return True
        except IntegrityError:
            # Two outcomes of one new action raced on the insert; the retry sees the winner's row.
            sess.rollback()
            if attempt == 2:
                raise
        finally:
            sess.close()
            remove_session()
    return False


def db_insert_body_event(row: dict[str, Any]) -> bool:
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from app.db import get_session, remove_session
    from app.models.embodied_body import EmbodiedBodyEventSQL

    sess = get_session()
    try:
        stmt = pg_insert(EmbodiedBodyEventSQL).values(**row).on_conflict_do_nothing(index_elements=["event_id"])
        result = sess.execute(stmt)
        sess.commit()
        return bool(result.rowcount)
    finally:
        sess.close()
        remove_session()


# ------------------------------------------------------------------ envelope handler
async def _publish_ack(bus: Any, env: BaseEnvelope, ack: PhysicalBodyStoredV1, *, service: ServiceRef) -> None:
    if bus is None:
        return
    from orion.core.bus.resilience import publish_with_reconnect

    msg = BaseEnvelope(
        kind=PHYSICAL_BODY_STORED_KIND,
        source=service,
        correlation_id=env.correlation_id,
        payload=ack.model_dump(mode="json"),
    )
    try:
        await publish_with_reconnect(bus, STORED_CHANNEL, msg, log_label="physical_body_stored")
    except Exception:  # noqa: BLE001 - a lost ack only means the Pi republishes; the row is committed
        logger.exception("physical_body_stored_publish_failed event_ids=%s", ack.event_ids)


async def handle_physical_body_envelope(
    env: BaseEnvelope,
    *,
    bus: Any,
    service: ServiceRef,
    dead_letter: Callable[[str, str, Any, str], None],
    upsert_action: Callable[..., bool] = db_upsert_action,
    insert_event: Callable[[dict[str, Any]], bool] = db_insert_body_event,
    mark_written: Optional[Callable[[bool, Optional[str]], None]] = None,
    mark_failed: Optional[Callable[[Any], None]] = None,
) -> Optional[PhysicalBodyStoredV1]:
    """Store one body envelope and ack it. Returns the ack sent (None when no ack is due)."""
    payload = env.payload
    corr = str(env.correlation_id or "")
    node = getattr(env.source, "node", None) if env.source is not None else None
    received_at = datetime.now(timezone.utc)
    body_id = (payload.get("body_id") if isinstance(payload, dict) else None) or "orion-body"
    body_id = body_id if isinstance(body_id, str) and body_id.strip() else "orion-body"

    async def _reject(reason: str) -> Optional[PhysicalBodyStoredV1]:
        logger.warning("physical_body_rejected kind=%s corr=%s reason=%s", env.kind, corr, reason)
        await asyncio.to_thread(dead_letter, env.kind, corr, payload, f"physical_body rejected: {reason}")
        eid = readable_event_id(env.kind, payload, trace_event_id(env))
        if not eid:
            return None
        ack = PhysicalBodyStoredV1(body_id=body_id, event_ids=[eid], rejected={eid: reason[:500]})
        await _publish_ack(bus, env, ack, service=service)
        return ack

    if env.kind not in HANDLED_KINDS:
        return await _reject(f"unknown_kind:{env.kind}")
    if not isinstance(payload, dict):
        return await _reject("payload_not_object")

    try:
        if env.kind == PHYSICAL_BODY_OUTCOME_KIND:
            out = PhysicalBodyOutcomeV1.model_validate(payload)
            eid = outcome_ack_id(out, trace_event_id(env))
            table = "embodied_action"
        else:
            state = PhysicalBodyStateV1.model_validate(payload)
            row = body_event_row(state, node=node, received_at=received_at, now=received_at)
            if row is None:
                return None  # heartbeat or publish-only change: never stored, never acked
            eid = state.event_id
            table = "embodied_body_event"
    except ValidationError as exc:
        return await _reject(f"invalid_payload: {exc.errors()[0].get('msg') if exc.errors() else exc}")

    try:
        if env.kind == PHYSICAL_BODY_OUTCOME_KIND:
            changed = await asyncio.to_thread(upsert_action, out, node=node, received_at=received_at)
        else:
            changed = await asyncio.to_thread(insert_event, row)
    except Exception as exc:  # noqa: BLE001 - not acked: the Pi republishes after its backoff
        logger.exception("physical_body_write_failed kind=%s event_id=%s", env.kind, eid)
        await asyncio.to_thread(dead_letter, env.kind, corr, payload, f"{table} write failed: {exc}")
        if mark_failed is not None:
            mark_failed(exc)  # write health counts it as a failure, not a skip
        return None

    if mark_written is not None:
        mark_written(bool(changed), table)
    logger.info("physical_body_stored table=%s event_id=%s changed=%s", table, eid, changed)
    ack = PhysicalBodyStoredV1(body_id=body_id, event_ids=[eid])
    await _publish_ack(bus, env, ack, service=service)
    return ack
